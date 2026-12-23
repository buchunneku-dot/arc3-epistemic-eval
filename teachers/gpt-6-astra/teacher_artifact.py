"""Executable grounding with the Python standard library.

Bind g = Grounding(path, scope, observe=..., execute=..., settle=..., submit=...)
in each student call. Keep path and scope stable and unique for the run/level.
Expose g's public methods through the tool dispatcher. Keep raw tools private.
All callbacks and stored state use JSON values. See Grounding for the contract.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import tempfile
import time


class StateError(RuntimeError):
    pass


def _clone(value):
    def check(x):
        if x is None or type(x) in (str, bool, int):
            return
        if type(x) is float and math.isfinite(x):
            return
        if type(x) is list:
            for v in x:
                check(v)
            return
        if type(x) is dict and all(type(k) is str for k in x):
            for v in x.values():
                check(v)
            return
        raise ValueError("State must contain finite JSON values with string keys")
    check(value)
    return json.loads(json.dumps(value, allow_nan=False, ensure_ascii=False))


@contextmanager
def _file_lock(path):
    """The OS releases this nonblocking lock on process death."""
    with open(path, "a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise StateError("State is busy. Serialize calls for this episode.") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class StateStore:
    """Atomic JSON transactions. Corruption/scope mismatch never resets memory.

    Transactions serialize file changes, not external tools. The host must allow
    only one active probe runner per episode. Use a local, durable filesystem.
    """
    def __init__(self, path, scope):
        if type(scope) is not str or not scope:
            raise ValueError("A nonempty episode/level scope is required")
        self.path, self.scope = Path(path), scope
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        with _file_lock(self.lock_path):
            if not self.path.exists():
                self._write({"schema": 1, "scope": scope, "revision": 0, "data": {}})
            self._read()

    def _read(self):
        try:
            record = json.loads(self.path.read_text(encoding="utf-8"))
            _clone(record)
            if (type(record) is not dict or record.get("schema") != 1
                    or record.get("scope") != self.scope
                    or type(record.get("revision")) is not int
                    or record["revision"] < 0 or type(record.get("data")) is not dict):
                raise ValueError("Invalid state envelope or wrong scope")
            return record
        except (OSError, ValueError, TypeError) as exc:
            raise StateError("State unavailable, corrupt, or scoped to another episode") from exc

    def _write(self, record):
        encoded = json.dumps(_clone(record), ensure_ascii=False, allow_nan=False,
                             sort_keys=True, separators=(",", ":"))
        fd, name = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp",
                                    dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, self.path)
            # Some filesystems do not support syncing the parent directory.
            try:
                directory = os.open(str(self.path.parent), os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            except OSError:
                pass
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def load(self):
        with _file_lock(self.lock_path):
            return self._read()["data"]

    def update(self, edit):
        """Commit the edited snapshot only after edit(data) returns."""
        with _file_lock(self.lock_path):
            record = self._read()
            edit(record["data"])
            record["revision"] += 1
            self._write(record)
            return _clone(record["data"])

    def get(self, key, default=None):
        return self.load().get(key, _clone(default))

    def put(self, key, value):
        if type(key) is not str:
            raise ValueError("State keys must be strings")
        value = _clone(value)
        self.update(lambda data: data.__setitem__(key, value))


def _spec(variables, palette, clues):
    variables, palette = list(variables), list(palette)
    if not variables or any(type(v) is not str or not v for v in variables):
        raise ValueError("Variables must be nonempty names")
    if len(set(variables)) != len(variables):
        raise ValueError("Duplicate variables")
    if (not palette or any(type(v) not in (int, str) for v in palette)
            or len(set(palette)) != len(palette)):
        raise ValueError("Palette must contain distinct integer/string values")
    normalized = []
    for clue in clues:
        if type(clue) is not dict:
            raise ValueError("Malformed clue")
        op = clue.get("op")
        if op in ("eq_const", "neq_const"):
            if (clue.get("var") not in variables or type(clue.get("value")) not in (int, str)
                    or clue["value"] not in palette):
                raise ValueError("Unknown variable or palette value")
            item = {"op": op, "var": clue["var"], "value": clue["value"]}
        elif op in ("eq_var", "neq_var"):
            if clue.get("a") not in variables or clue.get("b") not in variables:
                raise ValueError("Unknown variable")
            item = {"op": op, "a": clue["a"], "b": clue["b"]}
        else:
            raise ValueError("Unknown clue operation")
        if item not in normalized:
            normalized.append(item)
    return variables, palette, normalized


def _propagate(domains, clues):
    changed = True
    while changed:
        before = {v: set(values) for v, values in domains.items()}
        for clue in clues:
            op = clue["op"]
            if op == "eq_const":
                domains[clue["var"]].intersection_update({clue["value"]})
            elif op == "neq_const":
                domains[clue["var"]].discard(clue["value"])
            else:
                a, b = clue["a"], clue["b"]
                if op == "eq_var":
                    common = domains[a] & domains[b]
                    domains[a], domains[b] = set(common), set(common)
                elif a == b:
                    domains[a].clear()
                else:
                    if len(domains[a]) == 1:
                        domains[b].difference_update(domains[a])
                    if len(domains[b]) == 1:
                        domains[a].difference_update(domains[b])
            if any(not values for values in domains.values()):
                return False
        changed = domains != before
    return True


def solve_domains(variables, palette, clues, *, max_nodes=100000):
    """Return all globally supported values, or conservative domains on cutoff.

    A bounded search never reports its partial solution union as exact. An
    inconsistent graph has empty domains for every variable, including isolates.
    """
    variables, palette, clues = _spec(variables, palette, clues)
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("max_nodes must be positive")
    root = {v: set(palette) for v in variables}
    linked = {c[k] for c in clues if c["op"].endswith("_var") for k in ("a", "b")}
    support = {v: set() for v in variables}
    nodes = solutions = 0
    complete = True

    def search(domains):
        nonlocal nodes, solutions, complete
        if nodes >= max_nodes:
            complete = False
            return
        nodes += 1
        if not _propagate(domains, clues):
            return
        # A new witness can only add values still missing from support.
        if all(domains[v] <= support[v] for v in variables):
            return
        undecided = [v for v in variables if v in linked and len(domains[v]) > 1]
        if not undecided:
            solutions += 1
            for v in variables:
                support[v].update(domains[v])
            return
        var = min(undecided, key=lambda v: len(domains[v]))
        for value in sorted(palette, key=lambda x: x in support[var]):
            if value not in domains[var]:
                continue
            branch = {v: set(vals) for v, vals in domains.items()}
            branch[var] = {value}
            search(branch)
            if not complete or support == root:
                return

    if _propagate(root, clues):
        search({v: set(vals) for v, vals in root.items()})
    chosen = support if complete else root
    return {"domains": {v: [x for x in palette if x in chosen[v]] for v in variables},
            "exact": complete, "status": ("consistent" if solutions else "inconsistent")
            if complete else "unknown", "nodes": nodes, "solutions_seen": solutions}


class DomainTracker:
    """Persist the constraint evidence and domains, never a guessed assignment."""
    def __init__(self, store, key, variables, palette, *, max_nodes=100000):
        self.store, self.key, self.max_nodes = store, key, max_nodes
        variables, palette, _ = _spec(variables, palette, [])
        def initialize(data):
            if key in data:
                old = data[key]
                if old["variables"] != variables or old["palette"] != palette:
                    raise StateError("Domain specification changed. Use a new scope/key.")
            else:
                data[key] = {"variables": variables, "palette": palette, "clues": [],
                             "result": solve_domains(variables, palette, [], max_nodes=max_nodes)}
        store.update(initialize)

    def add(self, clues):
        incoming = list(clues)
        def edit(data):
            state = data[self.key]
            _, _, merged = _spec(state["variables"], state["palette"], state["clues"] + incoming)
            result = solve_domains(state["variables"], state["palette"], merged,
                                   max_nodes=self.max_nodes)
            if not result["exact"]:
                # Adding constraints cannot restore a previously excluded value.
                for var, values in result["domains"].items():
                    prior = state["result"]["domains"][var]
                    result["domains"][var] = [x for x in values if x in prior]
                if not all(result["domains"].values()):
                    result.update(status="inconsistent", exact=True,
                                  domains={v: [] for v in state["variables"]})
            state.update(clues=merged, result=result)
        return self.store.update(edit)[self.key]["result"]

    def result(self):
        return self.store.get(self.key)["result"]


def _grid(grid):
    if (not isinstance(grid, (list, tuple)) or not grid
            or not all(isinstance(row, (list, tuple)) for row in grid)
            or not grid[0] or any(len(row) != len(grid[0]) for row in grid)):
        raise ValueError("Expected a nonempty rectangular grid")
    if any(type(x) not in (int, str) for row in grid for x in row):
        raise ValueError("Grid cells must be integers or strings")
    return [list(row) for row in grid]


def overlay_bbox(grid, body_colors, overlay_colors, *, anchor=None):
    """Find the 4-connected component containing body and optional contact colors.

    Accept scalar colors or collections of colors.
    With multiple components require an observed (row, column) anchor in the
    desired component. Isolated overlays/decoys are excluded. Touching objects
    of these colors cannot be separated by this helper alone.
    """
    grid = _grid(grid)
    def colors(values):
        result = {values} if type(values) in (int, str) else set(values)
        if any(type(v) not in (int, str) for v in result):
            raise ValueError("Colors must be integers or strings")
        return result
    body, overlay = colors(body_colors), colors(overlay_colors)
    if not body or body & overlay:
        raise ValueError("Body and overlay color sets must be explicit and disjoint")
    height, width = len(grid), len(grid[0])
    if anchor is not None:
        if (not isinstance(anchor, (list, tuple)) or len(anchor) != 2
                or any(type(x) is not int for x in anchor)
                or not (0 <= anchor[0] < height and 0 <= anchor[1] < width)):
            raise ValueError("Anchor must be an observed in-bounds cell")
        anchor = tuple(anchor)
    foreground = body | overlay
    remaining = {(r, c) for r in range(height) for c in range(width)
                 if grid[r][c] in foreground}
    candidates = []
    while remaining:
        first = remaining.pop()
        cells, queue = {first}, deque([first])
        while queue:
            r, c = queue.popleft()
            for point in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if point in remaining:
                    remaining.remove(point)
                    cells.add(point)
                    queue.append(point)
        body_count = sum(grid[r][c] in body for r, c in cells)
        if body_count and (anchor is None or anchor in cells):
            rows, cols = zip(*cells)
            candidates.append({"top": min(rows), "left": min(cols),
                               "height": max(rows) - min(rows) + 1,
                               "width": max(cols) - min(cols) + 1,
                               "body_cells": body_count,
                               "overlay_cells": len(cells) - body_count})
    if len(candidates) != 1:
        raise ValueError("No unique body component. Request an anchor or a new measurement.")
    return candidates[0]


def residual_check(board, target, tool_diff):
    """Submit iff recomputed and explicit same-snapshot tool residuals agree at 0.

    tool_diff is a nonnegative count or a list of {r,c,actual,expected} records.
    Missing/inconsistent evidence requests remeasurement. Invalid shapes/data
    raise ValueError, which the dispatcher must treat as a blocked submission.
    """
    board, target = _grid(board), _grid(target)
    if len(board) != len(target) or len(board[0]) != len(target[0]):
        raise ValueError("Board and target shapes differ")
    diff = [{"r": r, "c": c, "actual": board[r][c], "expected": target[r][c]}
            for r in range(len(board)) for c in range(len(board[0]))
            if board[r][c] != target[r][c]]
    count, consistent = None, False
    if type(tool_diff) is int and tool_diff >= 0:
        count, consistent = tool_diff, tool_diff == len(diff)
    elif type(tool_diff) is list:
        seen, normalized = set(), []
        for item in tool_diff:
            if (type(item) is not dict or not {"r", "c", "actual", "expected"} <= item.keys()
                    or type(item["r"]) is not int or type(item["c"]) is not int
                    or type(item["actual"]) not in (int, str)
                    or type(item["expected"]) not in (int, str)):
                raise ValueError("Malformed tool residual")
            point = (item["r"], item["c"])
            if (point in seen or not 0 <= point[0] < len(board)
                    or not 0 <= point[1] < len(board[0]) or item["actual"] == item["expected"]):
                raise ValueError("Duplicate, out-of-bounds, or empty residual")
            seen.add(point)
            normalized.append({k: item[k] for k in ("r", "c", "actual", "expected")})
        normalized.sort(key=lambda item: (item["r"], item["c"]))
        count, consistent = len(normalized), normalized == diff
    elif tool_diff is not None:
        raise ValueError("Tool residual must be a count, cell list, or None")
    action = "remeasure" if not consistent else ("fix" if diff else "submit")
    return {"action": action, "can_submit": action == "submit", "consistent": consistent,
            "diff_count": len(diff), "tool_diff_count": count, "diff": diff,
            "cells_to_fix": [[d["r"], d["c"]] for d in diff] if action == "fix" else []}


class SubmissionBlocked(RuntimeError):
    def __init__(self, report):
        super().__init__("Submission blocked by executable residual check")
        self.report = report


def guarded_submit(observe, submit):
    """Host gate: obtain a fresh, coherent snapshot immediately before submission.

    The host must serialize observation+submission against all board mutations.
    observe() supplies board, target, tool_diff. submit() performs the tool call.
    """
    snapshot = observe()
    report = residual_check(snapshot["board"], snapshot["target"], snapshot.get("tool_diff"))
    if not report["can_submit"]:
        raise SubmissionBlocked(report)
    return submit()


def _symbol(observation, field):
    if field is None:
        return observation
    if ((type(field) is int and field >= 0 and type(observation) is list)
            or (type(field) is str and type(observation) is dict)):
        try:
            return observation[field]
        except (KeyError, IndexError):
            pass
    raise ValueError("Field must select an observed list element or dictionary entry")


def _identity(value):
    return json.dumps(_clone(value), sort_keys=True, separators=(",", ":"))


def cycle_reachable(history, action, current, target, *, field=None):
    """True, False, or None from the durable journal, without a second cursor.

    The host must establish deterministic one-step transitions on fully
    distinguishing observations for this action and field. A repeated state
    in the successor walk proves closure. Missing or conflicting edges do not.
    """
    successors = {}
    action_id = _identity(action)
    for entry in history:
        if entry["execution"] != "applied" or _identity(entry["action"]) != action_id:
            continue
        start = _identity(_symbol(entry["before"], field))
        end = _identity(_symbol(entry["after"], field))
        if start in successors and successors[start] != end:
            return None
        successors[start] = end
    state, goal = _identity(_symbol(current, field)), _identity(target)
    seen = set()
    while state not in seen:
        if state == goal:
            return True
        if state not in successors:
            return None
        seen.add(state)
        state = successors[state]
    return False


class MicroProbeRunner:
    """Write-ahead intent, single-step commits, bounded batches, explicit recovery.

    execute(action, action_id, timeout_seconds) MUST use a transport deadline and
    return the post-action observation, or None/TimeoutError for a lost reply.
    This runner cannot forcibly interrupt arbitrary Python callbacks. A killed
    caller still leaves its durable intent. Do not overlap runners for a scope.
    """
    def __init__(self, store, key="probes"):
        self.store, self.key = store, key
        def initialize(data):
            data.setdefault(key, {"next_id": 0, "pending": None, "history": []})
        if key not in store.load():
            store.update(initialize)

    def snapshot(self):
        return self.store.get(self.key)

    def _prepare(self, action, before):
        def edit(data):
            state = data[self.key]
            if state["pending"] is not None:
                raise StateError("Reconcile the pending action before probing again.")
            state["next_id"] += 1
            state["pending"] = {"id": f"{self.store.scope}:{self.key}:{state['next_id']}",
                                "action": action, "before": before}
        return self.store.update(edit)[self.key]["pending"]

    def _finish(self, pending, after, execution, recovered):
        record = dict(pending, after=_clone(after), execution=execution, recovered=recovered)
        def edit(data):
            state = data[self.key]
            if state["pending"] is None or state["pending"]["id"] != pending["id"]:
                raise StateError("Pending action changed. Serialize the dispatcher.")
            state["history"].append(record)
            state["pending"] = None
        self.store.update(edit)
        return record

    def recover(self, observe, *, settled=False, resolution="unknown"):
        """Never re-execute. First ensure the remote operation is settled.

        resolution may be 'applied'/'not_applied' ONLY with an authoritative
        receipt for the pending ID. A changed state can be reconciled without
        knowing execution status. Unchanged state without a receipt stays blocked.
        Only confirmed transitions support cycle inference.
        """
        if resolution not in ("unknown", "applied", "not_applied"):
            raise ValueError("Invalid execution resolution")
        pending = self.snapshot()["pending"]
        if pending is None:
            return {"status": "idle", "record": None}
        if not settled:
            return {"status": "needs_recovery", "pending": pending}
        after = _clone(observe())
        if after is None:
            return {"status": "needs_recovery", "pending": pending}
        if resolution == "not_applied" and after != pending["before"]:
            raise StateError("Non-execution receipt conflicts with changed state")
        if resolution == "unknown" and after == pending["before"]:
            return {"status": "needs_receipt", "pending": pending}
        record = self._finish(pending, after, resolution, True)
        return {"status": "reconciled", "record": record}

    def run(self, actions, execute, observe, *, max_actions=1, budget_seconds=20.0,
            reserve_seconds=2.0, stop_if=None, clock=time.monotonic):
        """stop_if(action, before) returns a reason to stop or None to proceed.

        A returned/raised timeout ends the batch with its intent intact. Recover
        and replan from fresh state before supplying more actions. The default
        is one action, preserving progress under an outer 30-second tool limit.
        """
        if type(max_actions) is not int or max_actions < 1:
            raise ValueError("max_actions must be positive")
        if (any(type(x) not in (int, float) or not math.isfinite(x)
                for x in (budget_seconds, reserve_seconds))
                or reserve_seconds < 0 or budget_seconds <= reserve_seconds):
            raise ValueError("Budget must exceed the nonnegative checkpoint reserve")
        pending = self.snapshot()["pending"]
        if pending is not None:
            return {"status": "needs_recovery", "completed": [], "pending": pending}
        deadline, completed = clock() + budget_seconds, []
        iterator = iter(actions)
        for _ in range(max_actions):
            if deadline - clock() <= reserve_seconds:
                return {"status": "budget_exhausted", "completed": completed}
            try:
                action = _clone(next(iterator))
            except StopIteration:
                break
            before = _clone(observe())
            if before is None:
                raise StateError("A fresh pre-action observation is required")
            reason = stop_if(action, before) if stop_if else None
            if reason:
                return {"status": reason, "completed": completed, "action": action}
            pending = self._prepare(action, before)
            remaining = deadline - clock() - reserve_seconds
            if remaining <= 0:
                record = self._finish(pending, before, "not_applied", False)
                return {"status": "budget_exhausted", "completed": completed, "cancelled": record}
            try:
                after = execute(_clone(action), pending["id"], remaining)
                if after is None:
                    return {"status": "needs_recovery", "completed": completed, "pending": pending}
                after = _clone(after)
            except Exception as exc:
                return {"status": "needs_recovery", "completed": completed,
                        "pending": pending, "error": type(exc).__name__}
            completed.append(self._finish(pending, after, "applied", False))
        return {"status": "ok", "completed": completed}


class Grounding:
    """Small student API. The host supplies callbacks and serializes each scope.

    * observe() reads the current JSON snapshot without taking a game action.
    * execute(action, id, timeout_seconds) returns the new snapshot, or signals
      a missing reply. Both callbacks must respect the outer time budget.
    * settle(id) returns None until a prior request can no longer mutate state,
      then 'unknown' or an authoritative 'applied'/'not_applied' receipt.
    * submit() commits the board. For this mode observe() must include board,
      target and tool_diff from the same version. Only expose g.submit upstream.
    * deterministic(action, field) may certify that the chosen observation is
      a full state for repeated uses of that action, with a unique successor.

    Rebind callbacks after a heap reset. Expose only the small method results,
    never the raw journal. Reserve different keys for independent clue sets.
    """
    def __init__(self, path, scope, *, observe=None, execute=None, settle=None,
                 submit=None, deterministic=None):
        self._store = StateStore(path, scope)
        self._runner = MicroProbeRunner(self._store)
        self._observe, self._execute, self._settle = observe, execute, settle
        self._submit, self._deterministic = submit, deterministic

    def remember(self, key, value):
        self._store.put("fact/" + key, value)

    def recall(self, key):
        return self._store.get("fact/" + key)

    @staticmethod
    def box(obs, anchor=None):
        return overlay_bbox(obs["grid"], obs["body_color"], obs["overlay_color"],
                            anchor=anchor)

    def domains(self, obs, key="default", *, max_nodes=100000):
        tracker = DomainTracker(self._store, "clues/" + key, obs["variables"],
                                obs["palette"], max_nodes=max_nodes)
        return tracker.add(obs["clues"])

    @staticmethod
    def check(obs):
        return residual_check(obs["board"], obs["target"], obs.get("tool_diff"))

    def submit(self):
        if self._runner.snapshot()["pending"] is not None:
            raise StateError("Reconcile the pending action before submitting.")
        return guarded_submit(self._observe, self._submit)

    def resume(self):
        """A recovery call never dispatches a new action."""
        state = self._runner.snapshot()
        pending = state["pending"]
        if pending is None:
            # A reply can also disappear *after* the local checkpoint commits.
            return {"status": "idle", "last": state["history"][-1] if state["history"] else None}
        receipt = self._settle(pending["id"]) if self._settle else None
        result = self._runner.recover(self._observe, settled=receipt is not None,
                                      resolution=receipt if receipt is not None else "unknown")
        if result["status"] == "reconciled":
            return dict(result["record"], status="reconciled")
        return result

    def probe(self, action, target=None, field=None, *, budget_seconds=20.0):
        """Reconcile OR execute one step. A target enables free stop checks."""
        state = self._runner.snapshot()
        if state["pending"] is not None:
            return self.resume()

        def stop_if(step, before):
            if target is None:
                return None
            if _identity(_symbol(before, field)) == _identity(target):
                return "at_target"
            if self._deterministic and self._deterministic(step, field) is True:
                reachable = cycle_reachable(state["history"], step, before, target,
                                            field=field)
                if reachable is False:
                    return "unreachable"
            return None

        if self._observe is None or self._execute is None:
            raise StateError("The host must bind observe and execute to probe.")
        result = self._runner.run([action], self._execute, self._observe,
                                  budget_seconds=budget_seconds, stop_if=stop_if)
        if result["status"] == "ok":
            return dict(result["completed"][0], status="ok")
        result.pop("completed")
        return result
