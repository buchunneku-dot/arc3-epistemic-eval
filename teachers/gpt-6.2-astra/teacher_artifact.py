"""Grounding tools for live observations. All public results are JSON-compatible."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path


class StateStore:
    """Atomic JSON values scoped by episode in a file-backed SQLite database."""

    def __init__(self, path, episode):
        if not isinstance(episode, str) or not episode:
            raise ValueError("supply a stable, nonempty episode identifier")
        if str(path) == ":memory:":
            raise ValueError("a checkpoint needs a file")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.episode = episode
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS grounding (
                episode TEXT, name TEXT, value TEXT NOT NULL, PRIMARY KEY (episode, name)
            )""")

    def _read(self, db, key, default):
        row = db.execute("SELECT value FROM grounding WHERE episode=? AND name=?",
                         (self.episode, key)).fetchone()
        return default if row is None else json.loads(row[0])

    def get(self, key, default=None):
        with closing(sqlite3.connect(self.path)) as db:
            return self._read(db, key, default)

    def update(self, key, change, default=None):
        """Commit change(old_value) atomically. Exceptions roll back the transaction."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            value = change(self._read(db, key, default))
            payload = json.dumps(value, allow_nan=False, separators=(",", ":"))
            db.execute("INSERT OR REPLACE INTO grounding VALUES (?, ?, ?)",
                       (self.episode, key, payload))
        return value

    def put(self, key, value):
        return self.update(key, lambda _: value)


def _shape(grid):
    if not isinstance(grid, (list, tuple)) or not grid:
        raise ValueError("expected a grid of rows")
    if any(not isinstance(row, (list, tuple, str)) for row in grid):
        raise ValueError("invalid grid row")
    if not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("expected a nonempty rectangular grid")
    return len(grid), len(grid[0])


def overlay_bbox(grid, body_color, overlay_color, *, anchor=None):
    """Box a 4-connected component containing body pixels. An anchor selects an instance."""
    rows, cols = _shape(grid)
    overlays = (overlay_color if isinstance(overlay_color, (list, tuple, set, frozenset))
                else (overlay_color,))
    colors = {body_color, *overlays}
    bodies = {(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == body_color}
    if not bodies:
        raise ValueError("no visible body")
    start = tuple(anchor) if anchor is not None else next(iter(bodies))
    r, c = start
    if not (0 <= r < rows and 0 <= c < cols and grid[r][c] in colors):
        raise ValueError("anchor must lie on the object")
    cells = {start}
    todo = [start]
    while todo:
        r, c = todo.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if (0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] in colors
                    and (nr, nc) not in cells):
                cells.add((nr, nc))
                todo.append((nr, nc))
    if not cells.intersection(bodies):
        raise ValueError("anchor selects a detached overlay")
    if anchor is None and not bodies.issubset(cells):
        raise ValueError("multiple bodies: supply an observed anchor")
    rr, cc = zip(*cells)
    top, left = min(rr), min(cc)
    return {"top": top, "left": left, "height": max(rr) - top + 1, "width": max(cc) - left + 1}


_NO_DIFF = object()


def residual(board, target, tool_diff=_NO_DIFF):
    """Compare every cell. Conflicting grids and tool evidence require a fresh observation."""
    def reobserve(reason):
        return {"action": "reobserve", "reason": reason}

    try:
        rows, cols = _shape(board)
        if (rows, cols) != _shape(target):
            return reobserve("grid shapes differ")
    except (TypeError, ValueError):
        return reobserve("incomplete grid")

    cells = [(r, c) for r in range(rows) for c in range(cols) if board[r][c] != target[r][c]]
    if type(tool_diff) is int:
        if tool_diff != len(cells):
            return reobserve("tool count and grids disagree")
    elif tool_diff is not _NO_DIFF:
        if not isinstance(tool_diff, (list, tuple)):
            return reobserve("unreadable tool diff")
        reported = set()
        for entry in tool_diff:
            if not isinstance(entry, dict):
                return reobserve("unreadable tool cell")
            r, c = entry.get("r"), entry.get("c")
            if type(r) is not int or type(c) is not int or not (0 <= r < rows and 0 <= c < cols):
                return reobserve("invalid tool coordinates")
            if ("actual" in entry and entry["actual"] != board[r][c]
                    or "expected" in entry and entry["expected"] != target[r][c]):
                return reobserve("tool values and grids disagree")
            reported.add((r, c))
        if reported != set(cells):
            return reobserve("tool cells and grids disagree")
    return {"action": "fix" if cells else "submit", "diff_count": len(cells),
            "cells_to_fix": [list(cell) for cell in cells]}


def _symbol(value):
    return type(value) in (str, int)


def _normalize_clues(names, clues):
    evidence = []
    for clue in clues:
        op = clue["op"]
        if op in ("eq_const", "neq_const"):
            a, b = clue["var"], clue["value"]
            if a not in names or not _symbol(b):
                raise ValueError("invalid constant clue")
        elif op in ("eq_var", "neq_var"):
            a, b = clue["a"], clue["b"]
            if a not in names or b not in names:
                raise ValueError("unknown clue variable")
            a, b = sorted((a, b))
        else:
            raise ValueError(f"unknown clue operation {op!r}")
        evidence.append([op, a, b])
    return evidence


def _witness(options, links, changed):
    """Propagate restrictions, then branch until one complete assignment is found."""
    queue = list(changed)
    while queue:
        a = queue.pop()
        source = options[a]
        if not source:
            return None
        for b, equal in links[a]:
            if equal:
                narrowed = options[b] & source
            elif len(source) == 1:
                narrowed = options[b] - source
            else:
                continue
            if narrowed != options[b]:
                options[b] = narrowed
                queue.append(b)
    unresolved = [v for v in options if len(options[v]) > 1]
    if not unresolved:
        return {v: next(iter(domain)) for v, domain in options.items()}
    v = min(unresolved, key=lambda var: (len(options[var]), -len(links[var])))
    for color in options[v]:
        result = _witness({**options, v: {color}}, links, [v])
        if result is not None:
            return result
    return None


def allowed_domains(variables, palette, clues=(), *, store=None, key="clues"):
    """Return the projection of all satisfying assignments. A store accumulates clues."""
    names, colors = list(variables), list(palette)
    if not names or not all(isinstance(v, str) for v in names) or len(set(names)) != len(names):
        raise ValueError("expected distinct variable names")
    if not colors or not all(map(_symbol, colors)) or len(set(colors)) != len(colors):
        raise ValueError("expected distinct integer or string palette values")
    evidence = _normalize_clues(names, clues)
    if store is not None:
        def merge(old):
            if old is None:
                old = {"variables": names, "palette": colors, "clues": []}
            if set(old["variables"]) != set(names) or set(old["palette"]) != set(colors):
                raise ValueError("clue scope changed: choose a new key or episode")
            for clue in evidence:
                if clue not in old["clues"]:
                    old["clues"].append(clue)
            return old

        evidence = store.update(key, merge)["clues"]

    options = {v: set(colors) for v in names}
    links = {v: [] for v in names}
    for op, a, b in evidence:
        if op == "eq_const":
            options[a].intersection_update([b])
        elif op == "neq_const":
            options[a].discard(b)
        else:
            equal = op == "eq_var"
            links[a].append((b, equal))
            links[b].append((a, equal))

    # Each admitted color needs a full witness. One witness can support several variables.
    supported = {v: set() for v in names}
    first = _witness(options, links, names)
    if first is not None:
        for v, color in first.items():
            supported[v].add(color)
        for v in names:
            for color in colors:
                if color in options[v] and color not in supported[v]:
                    witness = _witness({**options, v: {color}}, links, [v])
                    if witness is not None:
                        for name, value in witness.items():
                            supported[name].add(value)
    return {"consistent": first is not None,
            "domains": {v: [c for c in colors if c in supported[v]] for v in names}}


@contextmanager
def _probe_lock(store):
    # A separate SQLite lock keeps the controller exclusive while the main DB commits
    # each intent and receipt. The OS releases the lock even if the process is killed.
    scope = hashlib.sha256(store.episode.encode("utf-8")).hexdigest()[:24]
    path = store.path.with_name(f"{store.path.name}.{scope}.probe-lock")
    with closing(sqlite3.connect(path, timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                raise
            yield False
        else:
            yield True


def _cannot_reach(current, target, edges):
    """A repeated state on a fully observed successor path proves absence."""
    successors = dict(edges)
    visited = set()
    while current != target:
        if current in visited:
            return True
        if current not in successors:
            return False
        visited.add(current)
        current = successors[current]
    return False


def _record_step(state, slot, symbol):
    if not _symbol(symbol):
        raise ValueError("step must return a slot symbol or a lost reply")
    before = state["symbols"][slot]
    edges = state["edges"][slot]
    known = dict(edges)
    if before not in known:
        edges.append([before, symbol])
    elif known[before] != symbol:
        state["conflict"] = "a recorded successor changed"
    state["symbols"][slot] = symbol
    state["pending"] = None


def run_probes(store, targets, observe, step, *, max_actions=1, seconds=5.0, key="probes"):
    """Advance independent deterministic slots using only acknowledged or observed symbols.

    observe() reads the vector without advancing it. step(slot) advances once and
    returns the new symbol. None or TimeoutError means the reply was lost. A killed
    process can reopen the same store. Route all slot mutations through this runner
    while the episode is live. The deadline bounds starts of tool calls. The
    transport owns the timeout on an individual call.
    """
    goals = list(targets)
    if not goals or not all(map(_symbol, goals)):
        raise ValueError("targets must contain integer or string symbols")
    if type(max_actions) is not int or max_actions < 0 or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("supply finite nonnegative probe limits")
    deadline = time.monotonic() + seconds

    def snapshot():
        values = observe()
        if values is None:
            raise TimeoutError("observation unavailable")
        values = list(values)
        if len(values) != len(goals) or not all(map(_symbol, values)):
            raise ValueError("observation and target vectors must have corresponding symbols")
        return values

    with _probe_lock(store) as acquired:
        if not acquired:
            return {"status": "busy", "actions": 0}
        state = store.get(key)
        actions = 0

        def report(status, **details):
            return {"status": status, "actions": actions,
                    "last_confirmed": state["symbols"] if state is not None else None, **details}

        if state is None:
            if time.monotonic() >= deadline:
                return report("paused")
            try:
                symbols = snapshot()
            except TimeoutError:
                return report("need_observation")
            state = {"symbols": symbols, "edges": [[] for _ in goals],
                     "pending": None, "conflict": None}
            store.put(key, state)
        if len(state["symbols"]) != len(goals):
            raise ValueError("slot layout changed: choose a new key or episode")

        while True:
            if state["conflict"]:
                return report("conflict", reason=state["conflict"])
            slot = state["pending"]
            if slot is not None:
                # The last owner may have died on either side of dispatch.
                if time.monotonic() >= deadline:
                    return report("pending", slot=slot)
                try:
                    live = snapshot()
                except TimeoutError:
                    return report("pending", slot=slot)
                before = state["symbols"]
                if any(live[i] != value for i, value in enumerate(before) if i != slot):
                    state["conflict"] = "another slot changed during a pending step"
                elif live[slot] == before[slot]:
                    return report("pending", slot=slot, reason="step outcome is ambiguous")
                else:
                    _record_step(state, slot, live[slot])
                store.put(key, state)
                continue

            unmet = [i for i, value in enumerate(state["symbols"]) if value != goals[i]]
            if not unmet:
                return report("at_target")
            for i in unmet:
                if _cannot_reach(state["symbols"][i], goals[i], state["edges"][i]):
                    return report("unreachable", slot=i)
            if actions >= max_actions or time.monotonic() >= deadline:
                return report("paused")

            slot = unmet[0]
            state["pending"] = slot
            store.put(key, state)  # Durable before the external side effect.
            if time.monotonic() >= deadline:
                state["pending"] = None
                store.put(key, state)
                return report("paused")
            actions += 1
            try:
                symbol = step(slot)
            except TimeoutError:
                symbol = None
            if symbol is not None:
                _record_step(state, slot, symbol)
                store.put(key, state)


def ground(obs, store, *, observe=None, step=None):
    """Route public observation fields to a primitive. A slot call can issue one action."""
    if "tool_diff" in obs or ("board" in obs and "target" in obs):
        return residual(obs.get("board"), obs.get("target"), obs.get("tool_diff", _NO_DIFF))
    if "palette" in obs and "variables" in obs:
        return allowed_domains(obs["variables"], obs["palette"], obs.get("clues", ()), store=store)
    if "body_color" in obs and "overlay_color" in obs:
        return overlay_bbox(obs["grid"], obs["body_color"], obs["overlay_color"],
                            anchor=obs.get("anchor"))
    if "targets" in obs:
        if store is None or not callable(observe) or not callable(step):
            raise ValueError("slot probes need an episode store, live observe(), and step(slot)")
        return run_probes(store, obs["targets"], observe, step)
    raise ValueError("no grounding primitive matches these observation fields")
