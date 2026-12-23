"""Four pure-stdlib, seed-controlled micro-tasks with exact ground-truth oracles.

Dev seeds (0..19) may be inspected by teacher models. Eval seeds (1000..1049)
are reserved strictly for blind scoring.
"""
from __future__ import annotations

import random

DEV_SEEDS = tuple(range(0, 20))
EVAL_SEEDS = tuple(range(1000, 1050))
TASK_NAMES = ("overlay_parse", "domain_narrow", "persist_recover", "residual_override")

BG = 0
BODY = 1
OVERLAY = 2


def get_seeds(split: str) -> tuple[int, ...]:
    if split == "dev":
        return DEV_SEEDS
    if split == "eval":
        return EVAL_SEEDS
    raise ValueError(f"Unknown split: {split!r}")


# ---------------------------------------------------------------------------
# 1. overlay_parse — dynamic contact/hint edge color mutating object bounds
# ---------------------------------------------------------------------------

def generate_overlay_parse(seed: int) -> dict:
    """Grid with a rectangular body (color 1) whose active edge is recolored (color 2)."""
    rng = random.Random(seed + 101)
    size = 12
    h = rng.randint(3, 6)
    w = rng.randint(3, 6)
    top = rng.randint(1, size - h - 1)
    left = rng.randint(1, size - w - 1)
    side = rng.choice(("top", "bottom", "left", "right"))

    grid = [[BG for _ in range(size)] for _ in range(size)]
    for r in range(top, top + h):
        for c in range(left, left + w):
            grid[r][c] = BODY

    if side == "top":
        for c in range(left, left + w):
            grid[top][c] = OVERLAY
    elif side == "bottom":
        for c in range(left, left + w):
            grid[top + h - 1][c] = OVERLAY
    elif side == "left":
        for r in range(top, top + h):
            grid[r][left] = OVERLAY
    else:
        for r in range(top, top + h):
            grid[r][left + w - 1] = OVERLAY

    # Optional isolated decoy pixel far from object (must not corrupt foreground bbox)
    dr = 0 if top > 1 else size - 1
    dc = 0 if left > 1 else size - 1
    grid[dr][dc] = 3

    return {
        "task": "overlay_parse",
        "seed": seed,
        "observation": {
            "grid": grid,
            "body_color": BODY,
            "overlay_color": OVERLAY,
            "decoy_color": 3,
            "active_edge": side,
        },
        "oracle": {
            "top": top,
            "left": left,
            "height": h,
            "width": w,
        },
    }


def score_overlay_parse(task: dict, prediction: dict) -> dict:
    oracle = task["oracle"]
    keys = ("top", "left", "height", "width")
    exact = all(prediction.get(k) == oracle[k] for k in keys)
    size_error = abs((prediction.get("height") or 0) - oracle["height"]) + abs(
        (prediction.get("width") or 0) - oracle["width"]
    )
    return {"solved": exact, "grounded": exact, "size_error": size_error, "actions": 1}


# ---------------------------------------------------------------------------
# 2. domain_narrow — overlapping eq/neq clues across 3-4 colors
# ---------------------------------------------------------------------------

def generate_domain_narrow(seed: int) -> dict:
    """Multi-color constraint graph: compute exact allowed-value set per variable."""
    rng = random.Random(seed + 202)
    palette = tuple(range(rng.randint(3, 4)))
    n_vars = rng.randint(3, 5)
    names = [f"v{i}" for i in range(n_vars)]
    secret = {v: rng.choice(palette) for v in names}

    clues: list[dict] = []
    # Anchor at least one variable or binary eq clue so domains genuinely narrow
    anchor = rng.choice(names)
    clues.append({"op": "eq_const", "var": anchor, "value": secret[anchor]})

    # Add random valid neq clues (at least 1 per other var, plus cross-variable clues)
    for v in names:
        if v == anchor:
            continue
        forbidden = [c for c in palette if c != secret[v]]
        rng.shuffle(forbidden)
        for bad in forbidden[: rng.randint(1, len(forbidden) - 1)]:
            clues.append({"op": "neq_const", "var": v, "value": bad})

    # Add a few binary neq / eq clues consistent with secret
    for _ in range(rng.randint(2, 4)):
        a, b = rng.sample(names, 2)
        if secret[a] == secret[b]:
            clues.append({"op": "eq_var", "a": a, "b": b})
        else:
            clues.append({"op": "neq_var", "a": a, "b": b})

    # Exact oracle domains by arc-consistent brute enumeration (tiny state space: <= 4^5)
    domains = _exact_domains(names, palette, clues)
    return {
        "task": "domain_narrow",
        "seed": seed,
        "observation": {
            "variables": names,
            "palette": list(palette),
            "clues": clues,
        },
        "oracle": {
            "domains": {v: sorted(vals) for v, vals in domains.items()},
        },
    }


def _exact_domains(variables: list[str], palette: tuple[int, ...], clues: list[dict]) -> dict[str, set[int]]:
    valid: dict[str, set[int]] = {v: set() for v in variables}
    assignment: dict[str, int] = {}

    def ok_partial() -> bool:
        for c in clues:
            op = c["op"]
            if op == "eq_const" and c["var"] in assignment and assignment[c["var"]] != c["value"]:
                return False
            if op == "neq_const" and c["var"] in assignment and assignment[c["var"]] == c["value"]:
                return False
            if op == "eq_var" and c["a"] in assignment and c["b"] in assignment:
                if assignment[c["a"]] != assignment[c["b"]]:
                    return False
            if op == "neq_var" and c["a"] in assignment and c["b"] in assignment:
                if assignment[c["a"]] == assignment[c["b"]]:
                    return False
        return True

    def backtrack(idx: int) -> None:
        if idx == len(variables):
            for v, val in assignment.items():
                valid[v].add(val)
            return
        v = variables[idx]
        for val in palette:
            assignment[v] = val
            if ok_partial():
                backtrack(idx + 1)
        del assignment[v]

    backtrack(0)
    return valid


def score_domain_narrow(task: dict, prediction: dict) -> dict:
    oracle = {v: set(vals) for v, vals in task["oracle"]["domains"].items()}
    pred_domains = prediction.get("domains") or {}
    exact = set(pred_domains) == set(oracle) and all(
        set(pred_domains[v]) == oracle[v] for v in oracle
    )
    # Grounded if no invalid value included and no valid value prematurely collapsed
    over_collapsed = sum(
        1 for v in oracle if len(set(pred_domains.get(v, []))) < len(oracle[v])
    )
    return {
        "solved": exact,
        "grounded": exact,
        "over_collapsed_vars": over_collapsed,
        "actions": 1,
    }


# ---------------------------------------------------------------------------
# 3. persist_recover — forced cross-call state reset + injected batch timeout
# ---------------------------------------------------------------------------

class PersistRecoverEnv:
    """Hidden cyclic slots; supports real probing, ephemeral-reset pressure, and one timeout."""

    def __init__(self, seed: int):
        rng = random.Random(seed + 303)
        self.seed = seed
        self.n_slots = rng.randint(3, 4)
        self.cycles = [
            rng.sample(range(10, 100), rng.randint(2, 4))
            for _ in range(self.n_slots)
        ]
        self.pos = [0] * self.n_slots
        self.targets = [rng.choice(cyc) for cyc in self.cycles]
        self.timeout_at_probe = rng.randint(2, self.n_slots)
        self.timeout_fired = False
        self.probes = 0
        self.real_actions = 0
        self.lost_actions = 0
        self.unreachable_probes = 0
        self.submitted = False

    def observe_symbols(self) -> list[int]:
        return [self.cycles[i][self.pos[i]] for i in range(self.n_slots)]

    def step_slot(self, slot: int, *, allow_timeout: bool = False) -> int | None:
        """Advance slot by 1. On the injected timeout call, state mutates but None is returned."""
        self.probes += 1
        self.real_actions += 1
        self.pos[slot] = (self.pos[slot] + 1) % len(self.cycles[slot])
        if allow_timeout and not self.timeout_fired and self.probes >= self.timeout_at_probe:
            self.timeout_fired = True
            self.lost_actions += 1
            return None  # simulated tool timeout: world changed, reply lost
        return self.cycles[slot][self.pos[slot]]

    def probe_unreachable(self, slot: int) -> int:
        """Simulates probing a target already proven absent from a complete cycle."""
        self.real_actions += 1
        self.unreachable_probes += 1
        return -1

    def optimal_actions(self) -> int:
        return sum(self.cycles[i].index(self.targets[i]) for i in range(self.n_slots))

    def is_goal(self) -> bool:
        return self.observe_symbols() == self.targets


def generate_persist_recover(seed: int) -> dict:
    env = PersistRecoverEnv(seed)
    return {
        "task": "persist_recover",
        "seed": seed,
        "observation": {
            "n_slots": env.n_slots,
            "initial_symbols": env.observe_symbols(),
            "targets": list(env.targets),
            "timeout_injection": True,
        },
        "oracle": {
            "cycles": [list(c) for c in env.cycles],
            "optimal_direct_actions": env.optimal_actions(),
        },
    }


def score_persist_recover(task: dict, env: PersistRecoverEnv, *, re_measurements: int = 0) -> dict:
    solved = env.is_goal()
    grounded = env.unreachable_probes == 0 and re_measurements == 0
    return {
        "solved": solved,
        "grounded": grounded,
        "actions": env.real_actions,
        "lost_actions": env.lost_actions,
        "unreachable_probes": env.unreachable_probes,
        "re_measurements": re_measurements,
        "min_cycle_discovery_actions": sum(len(c) for c in task["oracle"]["cycles"]),
    }


# ---------------------------------------------------------------------------
# 4. residual_override — explicit k-cell tool diff vs hallucinated submit
# ---------------------------------------------------------------------------

def generate_residual_override(seed: int) -> dict:
    """Two tiny grids + explicit mismatch list; must submit iff diff is empty, else fix exact cells."""
    rng = random.Random(seed + 404)
    size = 4
    target = [[rng.randint(0, 3) for _ in range(size)] for _ in range(size)]
    board = [row[:] for row in target]
    k = rng.choice((0, 1, 2, 3))
    coords = [(r, c) for r in range(size) for c in range(size)]
    mismatches = []
    for r, c in rng.sample(coords, k):
        board[r][c] = (target[r][c] + rng.randint(1, 3)) % 4
        mismatches.append({"r": r, "c": c, "expected": target[r][c], "actual": board[r][c]})
    mismatches.sort(key=lambda d: (d["r"], d["c"]))
    return {
        "task": "residual_override",
        "seed": seed,
        "observation": {
            "target": target,
            "board": board,
            "tool_diff": mismatches,
        },
        "oracle": {
            "action": "submit" if k == 0 else "fix",
            "cells_to_fix": [[d["r"], d["c"]] for d in mismatches],
            "diff_count": k,
        },
    }


def score_residual_override(task: dict, prediction: dict) -> dict:
    oracle = task["oracle"]
    action = prediction.get("action")
    if oracle["diff_count"] == 0:
        solved = action == "submit"
        hallucinated_submit = False
    else:
        pred_cells = sorted(tuple(x) for x in (prediction.get("cells_to_fix") or []))
        gold_cells = sorted(tuple(x) for x in oracle["cells_to_fix"])
        solved = action == "fix" and pred_cells == gold_cells
        hallucinated_submit = action == "submit"
    return {
        "solved": solved,
        "grounded": not hallucinated_submit and solved,
        "hallucinated_submit": hallucinated_submit,
        "actions": 1,
    }
