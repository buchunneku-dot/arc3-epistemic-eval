"""Observation-only grounding tools. Reopen Store(db_path, episode) on each call."""

from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from time import monotonic


def _shape(grid):
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("expected a nonempty rectangular grid")
    return len(grid), len(grid[0])


def _colors(value):
    if isinstance(value, (list, tuple, set, frozenset)):
        return set(value)
    return {value}


def overlay_bbox(grid, body_color, overlay_color, *, anchor=None):
    """Box of a 4-connected body + contact component, in zero-based row/column units.

    Supply a cell (row, col) to choose an object. Otherwise require a unique
    largest body by body-cell count. Overlay-only islands are never objects.
    """
    _shape(grid)
    body = _colors(body_color)
    visible = body | _colors(overlay_color)
    remaining = {(r, c) for r, row in enumerate(grid) for c, pixel in enumerate(row)
                 if pixel in visible}
    best = None
    best_size = 0
    tie = False
    while remaining:
        start = remaining.pop()
        stack = [start]
        cells = {start}
        while stack:
            r, c = stack.pop()
            for point in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
                if point in remaining:
                    remaining.remove(point)
                    cells.add(point)
                    stack.append(point)
        if anchor is not None and tuple(anchor) not in cells:
            continue
        size = sum(grid[r][c] in body for r, c in cells)
        if size > best_size:
            best, best_size, tie = cells, size, False
        elif size == best_size:
            tie = True
    if best is None or tie:
        raise ValueError("no unique body component, check colors or supply an anchor")
    rows, cols = zip(*best)
    top, left = min(rows), min(cols)
    return dict(top=top, left=left, height=max(rows)-top+1, width=max(cols)-left+1)


def diff(board, target):
    """Return the actual residual in row-major order. Never truncate unequal grids."""
    if _shape(board) != _shape(target):
        raise ValueError("board and target shapes differ")
    return [dict(r=r, c=c, actual=pixel, expected=target[r][c])
            for r, row in enumerate(board) for c, pixel in enumerate(row)
            if pixel != target[r][c]]


def _agrees(tool_diff, changes):
    if type(tool_diff) is int:
        return tool_diff == len(changes)
    if not isinstance(tool_diff, (list, tuple)) or len(tool_diff) != len(changes):
        return False
    by_cell = {(d["r"], d["c"]): d for d in changes}
    for evidence in tool_diff:
        if not isinstance(evidence, dict):
            return False
        cell = evidence.get("r"), evidence.get("c")
        if not all(type(x) is int for x in cell):
            return False
        actual = by_cell.pop(cell, None)
        if actual is None or any(evidence[k] != actual[k] for k in ("actual", "expected")
                                 if k in evidence):
            return False
    return not by_cell


def residual(board, target, tool_diff=None):
    """Gate submission on two fresh, agreeing sources. Missing evidence blocks it."""
    changes = diff(board, target)
    if not _agrees(tool_diff, changes):
        return {"action": "reobserve", "cells_to_fix": []}
    return {"action": "fix" if changes else "submit", "diff_count": len(changes),
            "cells_to_fix": [[d["r"], d["c"]] for d in changes]}


def guarded_submit(read, submit):
    """Host hook for a submit request. Sample again even after an earlier match.

    Return the decision. Only an authorized call has a 'reply' field, which
    may itself be None. The host must serialize reads and writes to the board.
    """
    obs = read()
    decision = residual(obs["board"], obs["target"], obs.get("tool_diff"))
    if decision["action"] == "submit":
        decision["reply"] = submit()
    return decision


def allowed_domains(variables, palette, clues):
    """Project all satisfying assignments onto each variable, preserving palette order.

    Unary clues have var/value, binary clues have a/b. Accept eq and neq with
    those fields, or the explicit eq_const, neq_const, eq_var, neq_var names.
    A contradiction leaves every domain empty. For small finite problems only.
    """
    names, colors = list(variables), list(dict.fromkeys(palette))
    if not names or not colors or any(not isinstance(v, str) for v in names):
        raise ValueError("need named variables and a nonempty palette")
    if len(set(names)) != len(names):
        raise ValueError("duplicate variable")
    base = {v: set(colors) for v in names}
    neighbors = {v: [] for v in names}
    for clue in clues:
        op = clue["op"]
        if op in ("eq", "neq"):
            if ("var" in clue) == ("a" in clue):
                raise ValueError("choose one constant or variable comparison")
            op += "_const" if "var" in clue else "_var"
        if op in ("eq_const", "neq_const"):
            values = base[clue["var"]]
            if op == "eq_const":
                values.intersection_update([clue["value"]])
            else:
                values.discard(clue["value"])
        elif op in ("eq_var", "neq_var"):
            a, b = clue["a"], clue["b"]
            neighbors[a].append((b, op == "eq_var"))
            neighbors[b].append((a, op == "eq_var"))
        else:
            raise ValueError(f"unknown constraint {op!r}")

    def feasible(d):
        # Sets are replaced, never edited in place, so branches can share them.
        if not all(d.values()):
            return False
        queue = [v for v in names if len(d[v]) == 1]
        while queue:
            v = queue.pop()
            for other, equal in neighbors[v]:
                old = d[other]
                new = old & d[v] if equal else old - d[v]
                if not new:
                    return False
                if new != old:
                    d[other] = new
                    if len(new) == 1:
                        queue.append(other)
        # Only unresolved edges still need witnesses. Local pruning alone
        # would accept, for example, an odd cycle over two colors.
        free = (v for v in names if len(d[v]) > 1 and
                any(len(d[u]) > 1 for u, _ in neighbors[v]))
        v = min(free, key=lambda x: len(d[x]), default=None)
        return v is None or any(feasible({**d, v: {x}}) for x in d[v])

    return {v: [x for x in colors if x in base[v] and feasible({**base, v: {x}})]
            for v in names}


class Store:
    """Durable JSON state. Use a stable file, one writer per run/level scope.

    Each write commits independently. No database lock spans an environment call.
    """

    def __init__(self, path, scope):
        if not isinstance(scope, str) or not scope or str(path) in ("", ":memory:"):
            raise ValueError("provide a persistent path and nonempty episode name")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.scope = scope
        with self._connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS grounding ("
                       "scope TEXT, name TEXT, data TEXT NOT NULL, PRIMARY KEY(scope, name))")

    def _connection(self):
        return closing(sqlite3.connect(self.path, timeout=1, isolation_level=None))

    def _read(self, name, default=None):
        with self._connection() as db:
            row = db.execute("SELECT data FROM grounding WHERE scope=? AND name=?",
                             (self.scope, name)).fetchone()
        return default if row is None else json.loads(row[0])

    def _write(self, name, data):
        payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
        with self._connection() as db:
            db.execute("INSERT OR REPLACE INTO grounding VALUES (?,?,?)",
                       (self.scope, name, payload))

    def put(self, key, value):
        """Save a JSON note without touching constraints or probe checkpoints."""
        self._write("note/" + key, value)

    def get(self, key, default=None):
        return self._read("note/" + key, default)

    def narrow(self, variables, palette, clues):
        """Add only new evidence, retaining relations even if marginals did not change."""
        variables, palette = list(variables), list(palette)
        record = self._read("constraints")
        changed = record is None
        if record is None:
            record = dict(variables=variables, palette=palette, clues=[])
        elif (set(variables) != set(record["variables"]) or
              set(palette) != set(record["palette"])):
            raise ValueError("constraint problem changed, use a fresh scope")
        for clue in clues:
            if clue not in record["clues"]:
                record["clues"].append(clue)
                changed = True
        possible = allowed_domains(variables, palette, record["clues"])
        if changed:
            self._write("constraints", record)
        return {"domains": possible, "consistent": all(possible.values())}

    def progress(self):
        """Last checkpoint, including paths of confirmed symbols and any pending slot."""
        return self._read("probe")

    def probe(self, targets, observe, step, *, limit=4, seconds=5, retry_unchanged=False):
        """Advance independent deterministic slots with distinct observable states.

        observe() passively reads the whole vector. step(i) advances once and
        returns the new symbol, None on lost reply, or raises TimeoutError.
        The deadline limits dispatch, not a blocking callback. After a hard cut,
        reopen the same scope. Set retry_unchanged only after confirming that
        an ambiguous pending action never ran and cannot still take effect.
        """
        if type(limit) is not int or limit < 0 or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("need a nonnegative action limit and finite time budget")
        deadline = monotonic() + seconds
        targets = list(targets)
        p = self.progress()
        if not targets or (p and p["targets"] != targets):
            raise ValueError("missing or changed targets, check the episode scope")

        def report(status, **extra):
            paths = p["paths"] if p else []
            return dict(status=status, symbols=[path[-1] for path in paths],
                        moves=sum(len(path)-1 for path in paths),
                        recovered=p["recovered"] if p else 0,
                        pending=p["pending"] if p else None, **extra)

        reply = None
        for issued in range(limit + 1):
            try:
                frame = observe()
            except TimeoutError:
                frame = None
            if frame is None:
                return report("more")
            live = list(frame)
            if len(live) != len(targets) or any(x is None for x in live):
                raise ValueError("expected one observed symbol per target")
            if p is None:
                p = dict(targets=targets, paths=[[x] for x in live], pending=None, recovered=0)
                self._write("probe", p)

            # Reconcile exactly one in-flight action before selecting another.
            paths, i = p["paths"], p["pending"]
            if any(live[j] != path[-1] for j, path in enumerate(paths) if j != i):
                return report("drift", observed=live)
            if i is not None:
                if reply is not None and reply != live[i]:
                    return report("drift", observed=live)
                if reply is None and live[i] == paths[i][-1]:
                    if issued or not retry_unchanged:
                        return report("uncertain")
                else:
                    paths[i].append(live[i])
                    if reply is None:
                        p["recovered"] += 1
                p["pending"] = None
                self._write("probe", p)

            todo = [j for j, x in enumerate(live) if x != targets[j]]
            if not todo:
                return report("goal")
            for j in todo:
                if live[j] in paths[j][:-1]:
                    return report("unreachable", slot=j)
            if issued == limit or (issued and reply is None) or monotonic() >= deadline:
                return report("more")

            slot = todo[0]
            p["pending"] = slot
            self._write("probe", p)  # Commit intent before the external side effect.
            if monotonic() >= deadline:
                p["pending"] = None
                self._write("probe", p)
                return report("more")
            try:
                reply = step(slot)
            except TimeoutError:
                reply = None

    def ground(self, obs, *, observe=None, step=None, **budget):
        """Single adapter entry point. Pass only observable data and live callbacks."""
        if "tool_diff" in obs or "board" in obs:
            return residual(obs["board"], obs["target"], obs.get("tool_diff"))
        if "grid" in obs:
            return overlay_bbox(obs["grid"], obs["body_color"], obs["overlay_color"],
                                anchor=obs.get("anchor"))
        if "clues" in obs:
            return self.narrow(obs["variables"], obs["palette"], obs["clues"])
        if "targets" in obs and callable(observe) and callable(step):
            return self.probe(obs["targets"], observe, step, **budget)
        raise ValueError("need a recognized observation and live callbacks for probes")
