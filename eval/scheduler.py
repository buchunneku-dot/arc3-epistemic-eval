"""D-prime compute-budget scheduler, adapted from public Affectify/tantan definitions.

This adjusts compute allocation across concurrent environments without modifying
game rules or model weights. See PROTOCOL.md for provenance and licenses.
"""
from __future__ import annotations

import math
import os
import threading
import time

PARAMS = dict(
    level_pow=0.5,
    eff_const=300.0,
    eff_pow=2.5,
    pace_pow=0.4,
    pace_ref=30000.0,
    c_action=0.1,
    action_scale=115.0,
    c_token=0.9,
    token_scale=225000.0,
    lin_floor=0.1,
    rel_pow=0.5,
    b1=10.0,
    b2=14.0,
    b3=16.0,
)
STATS = {"fresh_priced": 0}
_LOCAL = threading.local()


def value(level, actions, tokens, pace, total_levels, phi=1.0):
    """Compute D-prime marginal priority value for a running game state."""
    p = PARAMS
    level = max(1, int(level))
    try:
        n = int(total_levels)
        if n <= 0:
            n = 10
    except (TypeError, ValueError, OverflowError):
        n = 10
    nc = min(10, max(6, n))
    norm = 55.0 / (nc * (nc + 1) / 2)
    a, t = max(0.0, float(actions)), max(0.0, float(tokens))
    immediate = (1.0 + p["level_pow"] * (level - 1)) * norm
    immediate *= (p["eff_const"] / (p["eff_const"] + a)) ** p["eff_pow"]
    if pace > 0:
        immediate *= min(4.0, max(0.25, (p["pace_ref"] / max(1.0, pace)) ** p["pace_pow"]))
    relative = pace if pace > 0 else p["pace_ref"]
    scale = p["token_scale"] * min(2.0, max(0.5, relative / p["pace_ref"])) ** p["rel_pow"]
    chance = p["c_action"] * max(p["lin_floor"], 1.0 - a / p["action_scale"])
    chance += p["c_token"] * max(p["lin_floor"], 1.0 - t / scale)
    tail = (0.0, p["b1"], p["b2"], p["b3"])[min(max(0, n - level), 3)]
    return immediate * chance + tail * min(1.0, max(0.0, phi))


class PaceTracker:
    """Track average tokens spent per completed level."""

    def __init__(self):
        self.completed = 0
        self.tokens = 0.0

    def record_completion(self, tokens_used, reference_tokens=0.0):
        self.completed += 1
        self.tokens += max(0.0, float(tokens_used))

    def cost_multiplier(self):
        return self.tokens / self.completed if self.completed else 0.0


def priority_value(state, *, tail_fraction=None, **ignored):
    """Integer priority score for harness queue ordering."""
    phi = 1.0 if tail_fraction is None else float(tail_fraction)
    result = value(
        state.level,
        state.actions,
        state.tokens,
        float(getattr(state, "cost_multiplier", 0.0) or 0.0),
        getattr(state, "total_levels", None),
        phi,
    )
    if not math.isfinite(result):
        raise ValueError("Non-finite scheduler priority")
    return max(1, int(result * 1000.0))


def install(tool_agent, solver):
    """Patch a compatible harness scheduler in place with explicit checks."""
    required = (
        "priority_value",
        "ProgressPace",
        "_PriorityGate",
        "PrioritySnapshot",
        "_PRIORITY_UNTRIMMED_BASE",
        "_PRIORITY_BAND",
    )
    for name in required:
        if not hasattr(tool_agent, name):
            raise RuntimeError(f"Harness lacks {name}; refusing partial patch")
    gate_cls, session_cls = tool_agent._PriorityGate, solver._HarnessGameSession
    for name in ("acquire", "_enqueue_and_wait", "_snapshot_priority"):
        if not callable(getattr(gate_cls, name, None)):
            raise RuntimeError(f"Scheduler lacks {name}")
    if getattr(gate_cls.acquire, "_epistemic_eval_v1", False):
        return
    tool_agent.priority_value = priority_value
    tool_agent.ProgressPace = PaceTracker
    os.environ.update(
        ARC3_PRIORITY_PACE="1",
        ARC3_PRIORITY_REFRESH_QUEUE="1",
        ARC3_PRIORITY_TAIL_FADE="1",
        ARC3_PRIORITY_TAIL_FADE_FRACTION="0.4",
    )
    original_play, original_acquire = session_cls.play, gate_cls.acquire

    def play(self, *args, **kwargs):
        run = getattr(getattr(self, "game", None), "game_run", None)
        _LOCAL.total_levels = getattr(run, "number_of_levels", None)
        try:
            return original_play(self, *args, **kwargs)
        finally:
            _LOCAL.total_levels = None

    def acquire(self, priority):
        floor = tool_agent._PRIORITY_UNTRIMMED_BASE - tool_agent._PRIORITY_BAND
        if priority < floor:
            return original_acquire(self, priority)
        snapshot = tool_agent.PrioritySnapshot(1, 0, 0.0, 0.0, getattr(_LOCAL, "total_levels", None))
        new_priority = self._snapshot_priority(snapshot, time.monotonic())
        with self._cond:
            self._enqueue_and_wait(new_priority, snapshot)
        STATS["fresh_priced"] += 1

    acquire._epistemic_eval_v1 = True
    session_cls.play, gate_cls.acquire = play, acquire
