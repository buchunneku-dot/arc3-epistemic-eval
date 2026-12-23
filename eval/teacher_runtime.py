"""Measure teacher calls in cooperative experiments and adapt tools to pixel games."""
from __future__ import annotations

from functools import wraps
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

ADOPTION_METRIC = "successful_public_call_per_python_turn_v2"
GAME_ADAPTER = "observed_grid_tools_v2"

GAME_CONTRACT = """\n\n## Optional teacher tools
- `teacher.remember(key, value)` stores a JSON fact under a string key for this episode.
  `teacher.recall(key, default=None)` reads it across Python calls.
- `teacher.box(GRID, body_color, overlay_color, anchor=None)` returns a dict with top, left,
  height and width. Infer the two color IDs and optional [row, col] anchor from the grid.
- `teacher.check(board, target, tool_diff)` checks two grids against a mismatch count.
  Supply your own proposed target and observed count. The result dict has an action
  (submit, fix or reobserve) and cells_to_fix as [row, col] pairs.
Use only applicable tools, inspect their returns, and emit `ACTIONS` to act.
These helpers do not execute game actions. Persist useful findings across Python calls.
"""


class GameTools:
    """Adapt existing teacher primitives without supplying task semantics."""

    def __init__(self, module, path, episode):
        self.module = module
        store_type = module.Store if hasattr(module, "Store") else module.StateStore
        self.store = store_type(path, episode)

    def remember(self, key, value):
        self.store.put(key, value)

    def recall(self, key, default=None):
        return self.store.get(key, default)

    def box(self, grid, body_color, overlay_color, anchor=None):
        box = self.module.overlay_bbox(grid, body_color, overlay_color, anchor=anchor)
        return {key: box[key] for key in ("top", "left", "height", "width")}

    def check(self, board, target, tool_diff):
        check = self.module.residual if hasattr(self.module, "residual") else self.module.residual_check
        result = check(board, target, tool_diff)
        action = result["action"]
        return {"action": "reobserve" if action == "remeasure" else action,
                "cells_to_fix": result.get("cells_to_fix", [])}


def adoption_rate(adopted_turns, python_turns):
    """A missing denominator means no opportunity was observed."""
    return adopted_turns / python_turns if python_turns else None


class TeacherMonitor:
    """Log outer public calls; constructors and nested implementation calls are excluded."""

    def __init__(self, path):
        self.path = Path(path)
        self.enabled = False
        self.depth = 0
        self.next_id = 0

    def emit(self, event):
        # Flush each event so a process killed during a call retains its start.
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

    def wrap(self, fn, name, *, constructor=False):
        @wraps(fn)
        def measured(*args, **kwargs):
            record = self.enabled and self.depth == 0 and not constructor
            self.depth += 1
            call_id = None
            if record:
                self.next_id += 1
                call_id = self.next_id
                self.emit({"id": call_id, "method": name, "status": "started"})
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                if record:
                    self.emit({"id": call_id, "method": name, "status": "raised", "error": type(exc).__name__})
                raise
            else:
                if record:
                    self.emit({"id": call_id, "method": name, "status": "returned"})
                return result
            finally:
                self.depth -= 1
        return measured

    def instrument(self, module):
        for name, value in list(vars(module).items()):
            if getattr(value, "__module__", None) != module.__name__:
                continue
            if inspect.isfunction(value) and not name.startswith("_"):
                setattr(module, name, self.wrap(value, name))
            elif inspect.isclass(value):
                for method, descriptor in list(vars(value).items()):
                    if method.startswith("_") and method != "__init__":
                        continue
                    fn = descriptor.__func__ if isinstance(descriptor, (staticmethod, classmethod)) else descriptor
                    if not inspect.isfunction(fn):
                        continue
                    wrapped = self.wrap(fn, f"{name}.{method}", constructor=method == "__init__")
                    if isinstance(descriptor, (staticmethod, classmethod)):
                        wrapped = type(descriptor)(wrapped)
                    setattr(value, method, wrapped)


def run_instrumented(prelude, code, epilogue, *, work_dir, teacher_dir, timeout):
    """Execute a fresh process and return output plus call/error telemetry."""
    trace = work_dir / "_teacher_events.jsonl"
    trace.write_text("", encoding="utf-8")
    bootstrap = [
        "import sys",
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})",
        "from teacher_runtime import TeacherMonitor, GameTools",
        "sys.path.pop(0)",
        f"_monitor = TeacherMonitor({str(trace)!r})",
    ]
    if teacher_dir is not None:
        bootstrap += [
            f"sys.path.insert(0, {str(teacher_dir.resolve())!r})",
            "import teacher_artifact as _teacher_module",
            "_monitor.instrument(_teacher_module)",
        ]
    script = "\n".join(bootstrap + prelude + [
        "_monitor.enabled = True",
        f"exec(compile({code!r}, '<student>', 'exec'))",
        "_monitor.enabled = False",
    ] + epilogue)
    # Keep the model client's credentials and the repository's reference solvers
    # out of the default student environment. This process is not a sandbox.
    child_env = {k: v for k, v in os.environ.items()
                 if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP", "TMPDIR", "LANG"}}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-"], input=script, env=child_env,
            cwd=str(work_dir), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
        )
        timed_out = False
        returncode = proc.returncode
        output = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()[:2000]
    except subprocess.TimeoutExpired:
        timed_out, returncode = True, None
        output = f"TIMEOUT after {timeout}s"

    calls = {}
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # A killed process may leave a partial final line.
        calls[event["id"]] = event
    events = list(calls.values())
    succeeded = sum(e["status"] == "returned" for e in events)
    metrics = {
        "metric": ADOPTION_METRIC,
        "teacher_calls_started": len(events),
        "teacher_calls_succeeded": succeeded,
        "teacher_calls_failed": sum(e["status"] == "raised" for e in events),
        "teacher_calls_incomplete": sum(e["status"] == "started" for e in events),
        "adopted": succeeded > 0,
        "runtime_error": returncode != 0,
        "timed_out": timed_out,
        "returncode": returncode,
        "events": events,
    }
    return output, metrics
