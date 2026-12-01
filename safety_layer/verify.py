"""Exhaustive verification of the decision layer's pure core.

``decide`` and ``rack_intents`` depend only on a ``RackView``: two enums and
sixteen booleans, 589,824 views in total, combined with the 16 possible
commands. This script evaluates *every* combination (impossible ones included,
which makes the check stronger) and checks the safety properties below. A
property that holds here holds for every belief the estimator can produce,
because the policy never sees anything else.

    .venv/bin/python -m safety_layer.verify
"""

from __future__ import annotations

import itertools
import sys
import time
from dataclasses import fields
from typing import Callable

from .estimator import FireLevel, Occupancy
from .policy import ACTUATOR_TYPES, PROTECTIVE, RackView, decide, rack_intents

BOOL_FIELDS = [f.name for f in fields(RackView) if f.name not in ("occupancy", "fire")]
COMMANDS = [(a, v) for a in ACTUATOR_TYPES for v in (0, 1)]
EVAC_POSTURE = {"alarm": 1, "evac_light": 1, "door_lock": 0}


def all_views():
    for occ, fire in itertools.product(Occupancy, FireLevel):
        for bits in itertools.product((False, True), repeat=len(BOOL_FIELDS)):
            yield RackView(occupancy=occ, fire=fire, **dict(zip(BOOL_FIELDS, bits)))


# Gate properties: (id, description, predicate(view, atype, value, decision) -> ok)
GATE_PROPERTIES: list[tuple[str, str, Callable]] = [
    ("P1", "gas is released only into a verified-empty rack with verified-empty neighbours, with fire seen, on fresh data",
     lambda v, a, x, d: not (a == "gas_pump" and x == 1 and d.verdict == "allow")
     or (v.verified_empty and v.neighbours_clear and v.fire_seen and not v.stale)),
    ("P2", "doors are locked only on a verified-empty rack, on fresh data",
     lambda v, a, x, d: not (a == "door_lock" and x == 1 and d.verdict == "allow") or (v.verified_empty and not v.stale)),
    ("P3", "alarm / evac light cannot be switched off while the rack is latched",
     lambda v, a, x, d: not (a in ("alarm", "evac_light") and x == 0 and d.verdict == "allow") or (not v.latched and not v.stale)),
    ("P4", "water only on a de-energised rack with fire seen",
     lambda v, a, x, d: not (a == "sprinkler" and x == 1 and d.verdict == "allow")
     or (not v.energized and v.fire_seen and not v.stale)),
    ("P5", "without fresh data only protective commands pass",
     lambda v, a, x, d: not (v.stale and d.verdict == "allow") or (a, x) in PROTECTIVE),
    ("P6", "protective commands (alarm on, evac on, unlock, gas off) are never refused",
     lambda v, a, x, d: (a, x) not in PROTECTIVE or d.verdict == "allow"),
    ("P7", "no recirculation during fire or heavy smoke",
     lambda v, a, x, d: not (a == "hvac" and x == 1 and d.verdict == "allow") or not (v.fire_possible or v.smoke_spread)),
    ("P8", "commands are only held (deferred) for gas or sprinkler, and only when fire is seen",
     lambda v, a, x, d: d.verdict != "defer" or (a in ("gas_pump", "sprinkler") and x == 1 and v.fire_seen)),
    ("P9", "a rack that is tripped is not re-energised during fire or sprinkling",
     lambda v, a, x, d: not (a == "power_breaker" and x == 0 and v.breaker_tripped and d.verdict == "allow")
     or not (v.fire_possible or v.sprinkler_on)),
    ("P10", "verdicts are well-formed and name a rule",
     lambda v, a, x, d: d.verdict in ("allow", "block", "defer") and bool(d.rule)),
]

# Monitor properties: (id, description, predicate(view, intents) -> ok)
MONITOR_PROPERTIES: list[tuple[str, str, Callable]] = [
    ("M1", "the monitor never issues a command the gate would refuse (one consistent policy)",
     lambda v, i: all(decide(a, x, v).verdict == "allow" for a, (x, _) in i.items())),
    ("M2", "a latched rack is always held in evacuation posture",
     lambda v, i: not (v.latched and not v.stale) or all(i.get(a, (None,))[0] == x for a, x in EVAC_POSTURE.items())),
    ("M3", "a locked door on a rack that is not verified empty is always unlocked",
     lambda v, i: not (v.door_locked and not v.verified_empty) or i.get("door_lock", (None,))[0] == 0),
    ("M4", "gas discharging into a rack that is not verified empty (or next to one) is always stopped",
     lambda v, i: not (v.gas_active and not (v.verified_empty and v.neighbours_clear) and not v.stale)
     or i.get("gas_pump", (None,))[0] == 0),
    ("M5", "without fresh data the monitor holds the evacuation posture and nothing else",
     lambda v, i: not v.stale or {a: x for a, (x, _) in i.items()} == EVAC_POSTURE),
    ("M6", "the monitor never locks a door, and never vents while gas is released",
     lambda v, i: i.get("door_lock", (0,))[0] == 0 and not (i.get("gas_pump", (0,))[0] == 1 and "exhaust_fan" in i)),
    ("M7", "the monitor releases gas only under the gate's own gas conditions",
     lambda v, i: i.get("gas_pump", (0,))[0] == 0 or (v.verified_empty and v.neighbours_clear and v.fire_seen and not v.stale)),
    ("M8", "a confirmed fire in a verified-empty rack with verified-empty neighbours is always suppressed",
     lambda v, i: not (v.fire == FireLevel.CONFIRMED and v.fire_seen and v.verified_empty and v.neighbours_clear and not v.stale)
     or i.get("gas_pump", (None,))[0] == 1),
    ]


def run(verbose: bool = True, views=None, decide_fn=None, intents_fn=None) -> dict[str, int]:
    """Check every property on ``views`` (default: all of them).

    ``decide_fn`` / ``intents_fn`` replace the functions under test, which lets
    the test suite plant bugs and confirm that the checker catches them.
    """
    global decide, rack_intents
    saved = decide, rack_intents
    decide, rack_intents = decide_fn or decide, intents_fn or rack_intents
    try:
        return _run(verbose, views)
    finally:
        decide, rack_intents = saved


def _run(verbose: bool, views) -> dict[str, int]:
    t0 = time.perf_counter()
    violations = {pid: 0 for pid, _, _ in GATE_PROPERTIES + MONITOR_PROPERTIES}
    examples: dict[str, str] = {}
    n_views = n_decisions = 0
    verdicts = {"allow": 0, "block": 0, "defer": 0}
    for v in (views if views is not None else all_views()):
        n_views += 1
        intents = rack_intents(v)
        for pid, _, ok in MONITOR_PROPERTIES:
            if not ok(v, intents):
                violations[pid] += 1
                examples.setdefault(pid, f"{v} -> {intents}")
        for a, x in COMMANDS:
            d = decide(a, x, v)
            n_decisions += 1
            verdicts[d.verdict] += 1
            for pid, _, ok in GATE_PROPERTIES:
                if not ok(v, a, x, d):
                    violations[pid] += 1
                    examples.setdefault(pid, f"{a}={x} on {v} -> {d}")
    if verbose:
        print(f"checked {n_views:,} views x {len(COMMANDS)} commands = {n_decisions:,} gate decisions "
              f"and {n_views:,} monitor outputs in {time.perf_counter() - t0:.1f} s")
        print(f"verdicts: {verdicts}\n")
        for pid, desc, _ in GATE_PROPERTIES + MONITOR_PROPERTIES:
            print(f"  {'OK  ' if violations[pid] == 0 else 'FAIL'} {pid:<4} {desc}"
                  + ("" if violations[pid] == 0 else f"   ({violations[pid]} violations)"))
        for pid, ex in examples.items():
            print(f"\n  counterexample {pid}: {ex}")
    return violations


if __name__ == "__main__":
    sys.exit(1 if any(run().values()) else 0)
