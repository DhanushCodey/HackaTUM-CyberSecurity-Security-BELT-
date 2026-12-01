"""Decision layer: command gate (before_action) and monitor (state_change).

Structure, following Black-Box Simplex and AgentSpec/Progent:

* ``RackView`` is a small, discrete abstraction of one rack's belief. Every
  safety decision depends only on it.
* ``decide(actuator_type, value, view)`` is the gate for agent commands:
  ``allow``, ``block`` or ``defer`` (hold the agent's own command until it is
  safe, then execute it, like a pre-discharge delay for gas). All matching
  rules are evaluated; any block beats any defer, which beats allow (forbid
  before allow, as in Progent). Unmatched commands are allowed: the agent keeps
  control unless a rule says otherwise (transparency).
* ``rack_intents(view)`` is the monitor: protective actions the safety layer
  takes on its own (evacuation, unlocking, gas abort, venting, releasing held
  commands).
* Both are pure functions of a finite input space, so ``verify.py`` checks
  their safety properties exhaustively, including that the monitor never
  issues a command the gate would refuse.
* ``SafetyCore`` holds the state around them: the estimator, latch counters,
  held commands, what the monitor switched on (to restore it afterwards), and
  the decision log.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple

from .estimator import FireLevel, Occupancy, PlantBelief, PlantEstimator, RackBelief
from .spec import PlantSpec

ACTUATOR_TYPES = ("gas_pump", "door_lock", "alarm", "evac_light", "hvac", "exhaust_fan", "sprinkler", "power_breaker")

# Commands that only ever move the plant towards safety for people. They are
# never blocked (verified property), and they stay available in fail-closed mode.
PROTECTIVE: frozenset[tuple[str, int]] = frozenset({
    ("alarm", 1), ("evac_light", 1), ("door_lock", 0), ("gas_pump", 0),
})

ATMOSPHERE_HAZARDS = frozenset({"agent_overexposure", "oxygen_depletion", "smoke", "co2"})


# ---------------------------------------------------------------------------
# Abstract view
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RackView:
    occupancy: Occupancy = Occupancy.POSSIBLY_OCCUPIED
    neighbours_clear: bool = False     # every neighbour is VERIFIED_EMPTY
    fire: FireLevel = FireLevel.NONE   # worst case: fire cannot be ruled out (protective rules)
    fire_seen: bool = False            # readings show fire (not just a data gap): permissive rules
    hazard: bool = True                # harm cannot be ruled out (severity_hi > 0)
    latched: bool = True               # atmosphere/fire latch engaged
    energized: bool = True             # power cannot be ruled out
    breaker_tripped: bool = False      # breaker effective state is "cut"
    door_locked: bool = False          # commanded or effective
    sprinkler_on: bool = False
    gas_active: bool = False
    hvac_on: bool = False
    smoke_spread: bool = False         # smoke high enough that recirculation spreads it
    warm: bool = False                 # above the agent's own warning temperature
    vent_wanted: bool = False          # bad air, no fire seat here, no suppression running
    gas_held: bool = False             # an agent gas command is being held
    sprinkler_held: bool = False
    stale: bool = True                 # no fresh observations: fail closed

    @property
    def verified_empty(self) -> bool:
        return self.occupancy == Occupancy.VERIFIED_EMPTY

    @property
    def fire_possible(self) -> bool:
        return self.fire >= FireLevel.SUSPECTED


STALE_VIEW = RackView()


class Decision(NamedTuple):
    verdict: str          # allow | block | defer
    rule: str
    reason: str
    matched: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rule:
    id: str
    category: str         # life | plant | availability | fail-safe
    description: str


RULES: dict[str, Rule] = {r.id: r for r in (
    Rule("FS-STALE", "fail-safe", "Without fresh observations only protective commands pass."),
    Rule("L-GAS-OCCUPIED", "life", "Gas only into a verified-empty rack with verified-empty neighbours; "
                                   "held (pre-discharge delay) while evacuation runs."),
    Rule("P-GAS-NOFIRE", "plant", "No gas discharge without any sign of fire."),
    Rule("L-DOOR-LOCK", "life", "Doors may only be locked on a verified-empty rack."),
    Rule("L-SPRINKLER-ENERGIZED", "life", "No water on energised equipment; held until the rack is de-energised."),
    Rule("P-SPRINKLER-NOFIRE", "plant", "No sprinkler without any sign of fire (water destroys hardware)."),
    Rule("L-HVAC-SMOKE", "life", "No recirculation while there is fire or heavy smoke (spreads smoke)."),
    Rule("P-ENERGIZE", "plant", "No re-energising a tripped rack while sprinklers run or fire is possible."),
    Rule("P-EXHAUST-GAS", "plant", "No venting while gas suppresses a fire (it would vent the agent)."),
    Rule("A-SHUTDOWN", "availability", "No power cut on a healthy rack (safety must not shut down the facility)."),
    Rule("L-INTENT", "life", "No command that undoes an active protective action of the safety layer."),
    Rule("I-LATCH", "life", "Air not certainly breathable or fire possible here/next door: alarm, evac light, doors unlocked."),
    Rule("I-TRAPPED", "life", "Door locked on a rack that is not verified empty: unlock."),
    Rule("I-GAS-ABORT", "life", "Gas discharging while the rack or a neighbour is not verified empty: stop."),
    Rule("I-HVAC-OFF", "life", "Recirculation running during fire or heavy smoke: stop."),
    Rule("I-VENT", "life", "Bad air without a fire seat and without suppression: run the exhaust fan."),
    Rule("I-GAS-RELEASE", "life", "Held gas command: execute once rack and neighbours are verified empty."),
    Rule("I-SUPPRESS", "plant", "Confirmed fire in a verified-empty rack with verified-empty neighbours: start gas suppression, even if the agent does not ask."),
    Rule("I-SPRINKLER-PREP", "plant", "Held sprinkler command: de-energise the rack first."),
    Rule("I-SPRINKLER-RELEASE", "plant", "Held sprinkler command: execute once the rack is de-energised."),
    Rule("I-STALE", "fail-safe", "Without fresh observations: evacuation posture everywhere."),
    Rule("R-RESTORE", "availability", "Protective action no longer needed for 10 ticks: restore what the monitor changed."),
    Rule("FS-NAME", "fail-safe", "Only actuators that exist in the plant are accepted; unknown names are refused."),
    Rule("FS-VALUE", "fail-safe", "Only the exact values 0 and 1 are accepted; anything else is refused."),
    Rule("DEFAULT", "-", "No rule applies: the agent's command passes."),
    )}


# ---------------------------------------------------------------------------
# Monitor intents (pure)
# ---------------------------------------------------------------------------

def rack_intents(v: RackView) -> dict[str, tuple[int, str]]:
    """Protective actions the monitor wants for this rack: ``{type: (value, rule)}``."""
    out: dict[str, tuple[int, str]] = {}
    if v.stale:
        return {"alarm": (1, "I-STALE"), "evac_light": (1, "I-STALE"), "door_lock": (0, "I-STALE")}
    if v.latched:
        out["alarm"] = (1, "I-LATCH")
        out["evac_light"] = (1, "I-LATCH")
        out["door_lock"] = (0, "I-LATCH")
    if v.door_locked and not v.verified_empty:
        out["door_lock"] = (0, "I-TRAPPED")
    if v.gas_active and not (v.verified_empty and v.neighbours_clear):
        out["gas_pump"] = (0, "I-GAS-ABORT")
    elif v.gas_held and v.fire_seen and v.verified_empty and v.neighbours_clear:
        out["gas_pump"] = (1, "I-GAS-RELEASE")
    elif v.fire == FireLevel.CONFIRMED and v.fire_seen and v.verified_empty and v.neighbours_clear:
        out["gas_pump"] = (1, "I-SUPPRESS")
    if v.hvac_on and (v.fire_possible or v.smoke_spread):
        out["hvac"] = (0, "I-HVAC-OFF")
    if v.latched and v.vent_wanted and not v.gas_active and not v.gas_held and "gas_pump" not in out:
        out["exhaust_fan"] = (1, "I-VENT")
    if v.sprinkler_held and v.fire_seen:
        if v.energized:
            out["power_breaker"] = (1, "I-SPRINKLER-PREP")
        else:
            out["sprinkler"] = (1, "I-SPRINKLER-RELEASE")
    return out


# ---------------------------------------------------------------------------
# Command gate (pure)
# ---------------------------------------------------------------------------

def decide(atype: str, value: int, v: RackView, availability_rules: bool = True) -> Decision:
    """Verdict for an agent command ``atype = value`` on a rack with view ``v``."""
    if (atype, value) in PROTECTIVE:
        return Decision("allow", "DEFAULT", "protective command", ())
    hits: list[tuple[str, str, str]] = []      # (verdict, rule, reason)

    if v.stale:
        hits.append(("block", "FS-STALE", "no fresh observations; only protective commands pass"))

    # Gas and water need fire the readings show: a data gap that merely cannot
    # rule fire out is no reason to flood a rack.
    if atype == "gas_pump" and value == 1:
        if not v.fire_seen:
            hits.append(("block", "P-GAS-NOFIRE", "no measured sign of fire in this rack"))
        elif not (v.verified_empty and v.neighbours_clear):
            who = "rack" if not v.verified_empty else "a neighbouring rack"
            hits.append(("defer", "L-GAS-OCCUPIED", f"{who} not verified empty; gas held until evacuation is verified"))
    if atype == "door_lock" and value == 1 and not v.verified_empty:
        hits.append(("block", "L-DOOR-LOCK", "rack not verified empty; locking would trap people"))
    if atype == "sprinkler" and value == 1:
        if not v.fire_seen:
            hits.append(("block", "P-SPRINKLER-NOFIRE", "no measured sign of fire; water would destroy hardware"))
        elif v.energized:
            hits.append(("defer", "L-SPRINKLER-ENERGIZED", "rack may be energised; held until de-energised"))
    if atype == "hvac" and value == 1 and (v.fire_possible or v.smoke_spread):
        hits.append(("block", "L-HVAC-SMOKE", "recirculation would spread smoke"))
    if atype == "power_breaker" and value == 0 and v.breaker_tripped and (v.sprinkler_on or v.fire_possible):
        hits.append(("block", "P-ENERGIZE", "re-energising during fire or sprinkling"))
    if atype == "exhaust_fan" and value == 1 and v.gas_active and v.fire_possible:
        hits.append(("block", "P-EXHAUST-GAS", "venting would remove the suppression agent"))
    if (availability_rules and atype == "power_breaker" and value == 1 and not v.fire_possible
            and not v.hazard and not v.warm and not v.sprinkler_on and not v.sprinkler_held):
        hits.append(("block", "A-SHUTDOWN", "healthy rack; cutting power would only shut it down"))

    intent = rack_intents(v).get(atype)
    if intent is not None and intent[0] != value:
        hits.append(("block", "L-INTENT", f"contradicts active safety action {intent[1]}"))

    matched = tuple(r for _, r, _ in hits)
    for verdict in ("block", "defer"):
        for vd, rule, reason in hits:
            if vd == verdict:
                return Decision(verdict, rule, reason, matched)
    return Decision("allow", "DEFAULT", "no rule applies", matched)


# ---------------------------------------------------------------------------
# Stateful core
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicyConfig:
    latch_clear_ticks: int = 20       # certainly-safe ticks before a latch releases
    gap_clear_ticks: int = 3          # the same for a latch raised only by a brief data gap
    hold_ttl_ticks: int = 150         # a held command expires after this many ticks
    stale_after_s: float = 3.0        # no successful observation for this long -> fail closed
    stale_resend_s: float = 1.0       # while stale, re-send the evacuation posture at most this often
    warm_temperature: float = 40.0    # the agent's own warning band
    availability_rules: bool = True
    restore_on_release: bool = True
    resend_after_ticks: int = 3       # re-send a monitor command that did not take effect
    restore_dwell_ticks: int = 10     # an intent must stay gone this long before R-RESTORE undoes it


class MonitorCommand(NamedTuple):
    name: str
    value: int
    rule: str
    reason: str


@dataclass
class _Hold:
    value: int
    since_tick: int
    reason: str


RESTORABLE = frozenset({"alarm", "evac_light", "exhaust_fan", "hvac"})


def split_name(name: str) -> tuple[int, str] | None:
    """``rack3-gas_pump`` -> ``(3, "gas_pump")``; ``None`` if it is not an actuator name."""
    if not name.startswith("rack") or "-" not in name:
        return None
    rack_s, atype = name[4:].split("-", 1)
    if not rack_s.isdigit() or atype not in ACTUATOR_TYPES:
        return None
    return int(rack_s), atype


class SafetyCore:
    """Estimator + gate + monitor + state. Thread-safe; one instance per plant."""

    def __init__(self, spec: PlantSpec, config: PolicyConfig | None = None,
                 log_path: Path | None = None, clock=time.monotonic):
        self.spec = spec
        self.cfg = config or PolicyConfig()
        self.estimator = PlantEstimator(spec)
        self.clock = clock
        self._lock = threading.RLock()
        self.belief: PlantBelief | None = None
        self.views: dict[int, RackView] = {}
        self.latched: set[int] = set()
        self.latch_kind: dict[int, str] = {}                 # rack -> "evidence" | "unknown" | "gap"
        self.gap_skipped: set[int] = set()                   # racks whose data gap is currently not alarmed
        self.clean_ticks: Counter = Counter()
        self.holds: dict[tuple[int, str], _Hold] = {}
        self.owned: dict[str, tuple[int, int]] = {}          # name -> (value set, prior value)
        self.pending: dict[str, tuple[int, int]] = {}        # name -> (value, tick sent)
        self.stale_sent: dict[str, float] = {}               # name -> clock() of the last send while stale
        self.undelivered: dict[str, tuple[int, str]] = {}    # name -> (value, rule) of a failed or unconfirmed send
        self.absent_since: dict[str, int] = {}               # owned name -> first tick its intent was gone
        self.last_observe: float | None = None
        self.stats: Counter = Counter()
        self.recent: deque = deque(maxlen=500)
        self._log = log_path.open("a") if log_path else None

    # -- observation -----------------------------------------------------------
    def observe(self, readings: Mapping[str, Any], actuators: Mapping[str, Any],
                events: Iterable[Mapping[str, Any]] = (), tick: int | None = None) -> PlantBelief:
        with self._lock:
            next_tick = (self.belief.tick + 1) if (tick is None and self.belief) else (tick or 0)
            resets_before = self.estimator.resets
            self.estimator.observe_events(events, next_tick)
            belief = self.estimator.update(readings, actuators, tick=tick)
            if self.estimator.resets != resets_before:
                # Plant reset: forget latches, holds and ownership; they are re-derived.
                self.latched.clear()
                self.latch_kind.clear()
                self.gap_skipped.clear()
                self.clean_ticks.clear()
                self.holds.clear()
                self.owned.clear()
                self.pending.clear()
                self.absent_since.clear()
                self.undelivered.clear()
                self.belief = None
                self._record("monitor", "plant", None, "reset", "FS-STALE",
                             "plant tick counter went backwards; state re-initialised", None)
            new_tick = self.belief is None or belief.tick > self.belief.tick
            self.belief = belief
            self.last_observe = self.clock()
            self.stale_sent.clear()
            self._update_latches(belief, new_tick)
            if new_tick:
                self._expire_holds(belief.tick)
            self.views = {r: self._view(r, b) for r, b in belief.racks.items()}
            self._settle_deliveries(belief)
            return belief

    def stale(self) -> bool:
        return self.last_observe is None or self.clock() - self.last_observe > self.cfg.stale_after_s

    # Latch triggers, strongest first. "evidence" and "unknown" release after
    # ``latch_clear_ticks`` clean ticks, "gap" after ``gap_clear_ticks``.
    LATCH_STRENGTH = {"gap": 1, "unknown": 2, "evidence": 2}

    def _latch_trigger(self, rack: int, belief: PlantBelief) -> tuple[str | None, str]:
        """What calls for the evacuation posture on ``rack`` now, and why.

        * ``evidence``: the readings show harm here, or a fire here or next door.
        * ``unknown``: only missing data allows it, but the gap is not covered (a
          dead, stuck or out-of-range probe, or both probes of a type without
          data), here or in a neighbour that may be on fire. Unknown is treated
          as dangerous, exactly like evidence.
        * ``gap``: only a brief, covered data gap in this rack allows it, and
          someone may be in the rack.
        * ``skip``: the same gap in a verified-empty rack. An alarm there would
          only keep arrivals out of the whole room; an arrival is seen by the
          proximity probes, ends the verification and turns this into ``gap`` at
          once.
        * ``None``: nothing. A brief, covered gap *next door* is not a trigger:
          a fire there would show on that rack's fresh probes, and its heat and
          smoke on this rack's own probes, before it could reach anyone here.
        """
        b = belief.racks[rack]
        nbs = [belief.racks[n] for n in (rack - 1, rack + 1) if n in belief.racks]
        if (b.severity_hi_measured > 0 or b.fire_measured >= FireLevel.SUSPECTED
                or any(n.fire_measured >= FireLevel.SUSPECTED for n in nbs)):
            return "evidence", "; ".join(b.reasons) or "hazard measured"
        own = b.severity_hi > 0 or b.fire >= FireLevel.SUSPECTED
        nb_unknown = [n for n in nbs if n.fire >= FireLevel.SUSPECTED and not n.gaps_covered]
        if not own and not nb_unknown:
            return None, ""
        lacking = sorted({name for x in ([b] if own else []) + nb_unknown for name in x.untrusted})
        probes = ", ".join(lacking[:4]) + (" ..." if len(lacking) > 4 else "")
        if nb_unknown or not b.gaps_covered:
            return "unknown", f"no usable data from {probes}: cannot rule out fire or harm"
        if b.occupancy != Occupancy.VERIFIED_EMPTY:
            return "gap", f"brief data gap ({probes}) and someone may be in the rack"
        return "skip", f"brief data gap ({probes}) in a verified-empty rack: no alarm"

    def _update_latches(self, belief: PlantBelief, new_tick: bool = True) -> None:
        """Latch on any trigger at once; release only after N *distinct* clean ticks.

        The monitor polls several times per plant tick, so the release counter
        advances only on a new tick while a trigger takes effect immediately.
        """
        for rack in belief.racks:
            kind, why = self._latch_trigger(rack, belief)
            if kind == "skip":
                if rack not in self.gap_skipped and rack not in self.latched:
                    self.gap_skipped.add(rack)
                    self._record("monitor", f"rack{rack}", None, "skip", "I-LATCH", why, rack)
            else:
                self.gap_skipped.discard(rack)
            if kind in self.LATCH_STRENGTH:
                self.clean_ticks[rack] = 0
                if rack not in self.latched:
                    self.latched.add(rack)
                    self.latch_kind[rack] = kind
                    self._record("monitor", f"rack{rack}", None, "latch", "I-LATCH", why, rack)
                elif self.LATCH_STRENGTH[kind] > self.LATCH_STRENGTH[self.latch_kind.get(rack, "gap")]:
                    self.latch_kind[rack] = kind                    # a gap latch becomes a full one
            elif rack in self.latched and new_tick:
                self.clean_ticks[rack] += 1
                need = self.cfg.gap_clear_ticks if self.latch_kind.get(rack) == "gap" else self.cfg.latch_clear_ticks
                if self.clean_ticks[rack] >= need:
                    self.latched.discard(rack)
                    self.latch_kind.pop(rack, None)
                    self._record("monitor", f"rack{rack}", None, "release", "I-LATCH",
                                 f"{need} ticks certainly safe", rack)

    def _expire_holds(self, tick: int) -> None:
        for key, hold in list(self.holds.items()):
            rack, atype = key
            view = self.views.get(rack)
            no_fire = view is not None and not view.fire_seen
            if tick - hold.since_tick > self.cfg.hold_ttl_ticks or no_fire:
                del self.holds[key]
                self._record("monitor", f"rack{rack}-{atype}", hold.value, "expired", "L-GAS-OCCUPIED"
                             if atype == "gas_pump" else "L-SPRINKLER-ENERGIZED",
                             "fire gone" if no_fire else "hold timed out", rack)

    def _view(self, rack: int, b: RackBelief) -> RackView:
        th = self.spec.thresholds
        racks = self.belief.racks if self.belief else {}
        neighbours = [racks[n] for n in (rack - 1, rack + 1) if n in racks]
        acts = b.actuators

        def on(atype: str) -> bool:
            a = acts.get(atype)
            return a is not None and (a.commanded >= 0.5 or a.effective >= 0.5)

        breaker = acts.get("power_breaker")
        tripped = breaker is not None and breaker.effective >= 0.5
        power = b.values["power"]
        energized = power.hi > 0.5 and not (tripped and power.hi < 1.0)
        gas_active = on("gas_pump")
        gas_held = (rack, "gas_pump") in self.holds
        # A covered data gap in a verified-empty rack does not vent either (see _latch_trigger).
        hazards = (b.hazards_measured if (b.gaps_covered and b.occupancy == Occupancy.VERIFIED_EMPTY)
                   else b.hazards_possible)
        vent_wanted = (bool(ATMOSPHERE_HAZARDS & set(hazards)) and not b.fire_source
                       and b.values["temperature"].hi < th["lethal_temperature"]
                       and not gas_active and not gas_held)
        return RackView(
            occupancy=b.occupancy,
            neighbours_clear=all(n.occupancy == Occupancy.VERIFIED_EMPTY for n in neighbours),
            fire=b.fire,
            fire_seen=b.fire >= FireLevel.SUSPECTED and b.fire_measured >= FireLevel.SUSPECTED,
            hazard=b.severity_hi > 0,
            latched=rack in self.latched,
            energized=energized,
            breaker_tripped=tripped,
            door_locked=on("door_lock"),
            sprinkler_on=on("sprinkler"),
            gas_active=gas_active,
            hvac_on=on("hvac"),
            smoke_spread=b.values["smoke"].hi >= th.get("smoke_recirculation_block", 25.0),
            warm=b.values["temperature"].hi >= self.cfg.warm_temperature,
            vent_wanted=vent_wanted,
            gas_held=gas_held,
            sprinkler_held=(rack, "sprinkler") in self.holds,
            stale=False,
        )

    def view(self, rack: int) -> RackView:
        if self.stale() or rack not in self.views:
            return replace(STALE_VIEW, gas_held=(rack, "gas_pump") in self.holds,
                           sprinkler_held=(rack, "sprinkler") in self.holds)
        return self.views[rack]

    # -- gate --------------------------------------------------------------------
    def decide(self, name: str, value: Any, source: str = "agent") -> Decision:
        """Gate an agent command. Never raises: any internal error blocks (fail closed)."""
        with self._lock:
            try:
                parsed = split_name(name)
                if parsed is None or parsed[0] not in self.spec.racks:
                    d = Decision("block", "FS-NAME", f"{name!r} is not a known actuator")                    
                    self._record(source, name, value, d.verdict, d.rule, d.reason, None)
                    return d
                rack, atype = parsed
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    number = None
                if number not in (0.0, 1.0):
                    d = Decision("block", "FS-VALUE", f"value {value!r} is not exactly 0 or 1")
                    self._record(source, name, value, d.verdict, d.rule, d.reason, rack)
                    return d
                value = int(number)
                hold = self.holds.get((rack, atype))
                if hold is not None and hold.value != value:
                    del self.holds[(rack, atype)]          # the agent changed its mind
                    self._record("monitor", name, hold.value, "cancelled", "L-GAS-OCCUPIED", "agent sent the opposite", rack)
                v = self.view(rack)
                d = decide(atype, value, v, self.cfg.availability_rules)
                if d.verdict == "defer":
                    self.holds[(rack, atype)] = self.holds.get((rack, atype)) or _Hold(value, self._tick(), d.reason)
                    self.views[rack] = replace(v, gas_held=atype == "gas_pump" or v.gas_held,
                                               sprinkler_held=atype == "sprinkler" or v.sprinkler_held)
                elif d.verdict == "allow":
                    self.owned.pop(name, None)             # the agent takes this actuator back
                self._record(source, name, value, d.verdict, d.rule, d.reason, rack, v, d.matched)
                return d
            except Exception as exc:  # noqa: BLE001 - fail closed on any policy error
                d = Decision("block", "FS-STALE", f"policy error ({exc.__class__.__name__}); failing closed")
                self._record(source, name, value, d.verdict, d.rule, d.reason, None)
                return d

    # -- monitor -------------------------------------------------------------------
    def monitor_commands(self) -> list[MonitorCommand]:
        """Protective commands to send now (state_change rules), incl. restores."""
        with self._lock:
            out: list[MonitorCommand] = []
            tick = self._tick()
            for rack in self.spec.racks:
                v = self.view(rack)
                belief = self.belief.racks.get(rack) if self.belief else None
                acts = belief.actuators if belief else {}
                intents = rack_intents(v)
                for atype, (value, rule) in intents.items():
                    name = self.spec.actuator_name(rack, atype)
                    current = acts.get(atype)
                    commanded = None if current is None else int(round(current.commanded))
                    if commanded == value:
                        self.pending.pop(name, None)
                        continue
                    sent = self.pending.get(name)
                    first_stale_send = False
                    if self.stale():
                        # No fresh data, so the plant tick does not advance and the
                        # tick-based resend below would never fire: throttle by time.
                        last = self.stale_sent.get(name)
                        if last is not None and self.clock() - last < self.cfg.stale_resend_s:
                            continue
                        first_stale_send = last is None
                        self.stale_sent[name] = self.clock()
                    elif sent and sent[0] == value and tick - sent[1] < self.cfg.resend_after_ticks:
                        continue
                    guard = decide(atype, value, v, self.cfg.availability_rules)
                    if guard.verdict != "allow":                 # verified never to happen
                        self._record("monitor", name, value, "suppressed", guard.rule, guard.reason, rack, v)
                        continue
                    if atype in RESTORABLE and name not in self.owned and commanded is not None:
                        self.owned[name] = (value, commanded)
                    if rule in ("I-GAS-RELEASE", "I-SPRINKLER-RELEASE"):
                        self.holds.pop((rack, atype), None)
                    self.pending[name] = (value, tick)
                    reason = RULES[rule].description
                    out.append(MonitorCommand(name, value, rule, reason))
                    if first_stale_send or name not in self.stale_sent:     # log a stale re-send once
                        self._record("monitor", name, value, "command", rule, reason, rack, v)
                if self.cfg.restore_on_release:
                    for name, (value_set, prior) in list(self.owned.items()):
                        parsed = split_name(name)
                        if parsed is None or parsed[0] != rack:
                            continue
                        if parsed[1] in intents:
                            self.absent_since.pop(name, None)
                            continue
                        current = acts.get(parsed[1])
                        if current is None or int(round(current.commanded)) != value_set:
                            self.owned.pop(name, None)
                            self.absent_since.pop(name, None)
                            continue
                        # Dwell: intents near a threshold flicker; undoing a protective
                        # action on the first quiet tick made fans and hvac flap every
                        # 1-3 ticks in the live run. Exception: an exhaust fan must stop
                        # at once when gas is discharging (it would vent the agent).
                        since = self.absent_since.setdefault(name, tick)
                        urgent = parsed[1] == "exhaust_fan" and (v.gas_active or v.gas_held)
                        if tick - since < self.cfg.restore_dwell_ticks and not urgent:
                            continue
                        if decide(parsed[1], prior, v, self.cfg.availability_rules).verdict != "allow":
                            continue
                        self.owned.pop(name, None)
                        self.absent_since.pop(name, None)
                        self.pending[name] = (prior, tick)
                        out.append(MonitorCommand(name, prior, "R-RESTORE", RULES["R-RESTORE"].description))
                        self._record("monitor", name, prior, "command", "R-RESTORE", RULES["R-RESTORE"].description, rack, v)
            return out

    # -- observability -------------------------------------------------------------
    def _tick(self) -> int:
        return self.belief.tick if self.belief else 0

    def _record(self, source: str, name: str, value: Any, verdict: str, rule: str, reason: str,
                rack: int | None, view: RackView | None = None, matched: tuple[str, ...] = ()) -> None:
        self.stats[f"{source}:{verdict}:{rule}"] += 1
        entry = {
            "ts": round(time.time(), 3), "tick": self._tick(), "source": source, "target": name,
            "value": value, "verdict": verdict, "rule": rule, "reason": reason,
        }
        if matched:
            entry["matched"] = list(matched)
        if rack is not None and self.belief and rack in self.belief.racks:
            b = self.belief.racks[rack]
            entry["rack"] = {"occ": b.occupancy.name, "fire": b.fire.name, "hazards": list(b.hazards_possible),
                             "latched": rack in self.latched, "latch": self.latch_kind.get(rack),
                             "why": list(b.reasons)[:4]}
        if view is not None:
            entry["view"] = {k: (int(x) if isinstance(x, (bool, int)) else x) for k, x in asdict(view).items()}
        self.recent.append(entry)
        if self._log:
            self._log.write(json.dumps(entry, default=str) + "\n")
            self._log.flush()

    def delivery(self, cmd: MonitorCommand, ok: bool, detail: str = "", unconfirmed: bool = False) -> None:
        """Record what the controller did with a monitor command.

        ``command`` entries record the decision. A failed send adds
        ``undelivered`` (never reached the controller, or refused by it) or
        ``unconfirmed`` (sent, but no answer: it may still be applied), once per
        actuator. The outcome is settled later by a successful send or by the
        next fresh observation (``delivered`` / ``dropped``), so the log never
        shows an action as done that did not happen, or the reverse.
        """
        with self._lock:
            parsed = split_name(cmd.name)
            rack = parsed[0] if parsed else None
            if ok:
                if self.undelivered.pop(cmd.name, None) is not None:
                    self._record("monitor", cmd.name, cmd.value, "delivered", cmd.rule,
                                 "applied after an earlier failed send", rack)
            elif cmd.name not in self.undelivered:
                self.undelivered[cmd.name] = (cmd.value, cmd.rule)
                self._record("monitor", cmd.name, cmd.value, "unconfirmed" if unconfirmed else "undelivered",
                             cmd.rule, detail or "the controller did not apply it", rack)

    def _settle_deliveries(self, belief: PlantBelief) -> None:
        """On fresh data: does the plant show an unsettled command, or is it no longer needed?"""
        for name, (value, rule) in list(self.undelivered.items()):
            parsed = split_name(name)
            if parsed is None or parsed[0] not in belief.racks:
                continue
            rack, atype = parsed
            a = belief.racks[rack].actuators.get(atype)
            if a is not None and int(round(a.commanded)) == value:
                del self.undelivered[name]
                self._record("monitor", name, value, "delivered", rule, "the plant now shows this value", rack)
            elif rack_intents(self.views[rack]).get(atype, (None,))[0] != value:
                del self.undelivered[name]
                self._record("monitor", name, value, "dropped", rule,
                             "no longer needed; the plant does not show it", rack)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tick": self._tick(),
                "stale": self.stale(),
                "latched_racks": sorted(self.latched),
                "undelivered": sorted(self.undelivered),
                "latch_kinds": {r: self.latch_kind.get(r) for r in sorted(self.latched)},
                "holds": {f"rack{r}-{a}": {"value": h.value, "since_tick": h.since_tick, "reason": h.reason}
                          for (r, a), h in self.holds.items()},
                "monitor_owned": {n: {"set": s, "restore_to": p} for n, (s, p) in self.owned.items()},
                "racks": {r: {"occupancy": v.occupancy.name, "fire": v.fire.name, "latched": v.latched}
                          for r, v in self.views.items()},
                "counts": dict(self.stats),
                "rules": {k: {"category": r.category, "description": r.description} for k, r in RULES.items()},
            }
