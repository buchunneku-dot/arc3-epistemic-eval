"""Run with python self_test.py. Only synthetic fixtures and a temporary store."""
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from teacher_artifact import (Grounding, MicroProbeRunner, StateError, StateStore,
                              SubmissionBlocked, cycle_reachable, guarded_submit,
                              overlay_bbox, residual_check, solve_domains)


class Measurements(unittest.TestCase):
    def test_moving_overlay_and_decoys(self):
        for side in ("top", "bottom", "left", "right"):
            with self.subTest(side=side):
                body = [list("red") for _ in range(5)]
                height, width = len(body), len(body[0])
                for r in range(height):
                    for c in range(width):
                        if {"top": r == 0, "bottom": r == height - 1,
                            "left": c == 0, "right": c == width - 1}[side]:
                            body[r][c] = "!"
                margin = 2
                grid = [["."] * (width + 2 * margin) for _ in range(height + 2 * margin)]
                for r, row in enumerate(body, margin):
                    grid[r][margin:margin + width] = row
                grid[0][0], grid[-1][-1] = "!", "?"
                box = Grounding.box(dict(grid=grid, body_color=list("red"), overlay_color="!"))
                self.assertEqual([box[k] for k in ("top", "left", "height", "width")],
                                 [margin, margin, height, width])
                self.assertEqual(box["overlay_cells"], width if side in ("top", "bottom") else height)

    def test_component_ambiguity_and_shape(self):
        grid = [list("ab..a"), list("aa..."), list("..b..")]
        with self.assertRaises(ValueError):
            overlay_bbox(grid, "a", "b")
        box = overlay_bbox(grid, "a", "b", anchor=[0, 0])
        self.assertEqual((box["height"], box["width"], box["overlay_cells"]), (2, 2, 1))
        for invalid in ([], [["b"]], [["a"], ["a", "a"]]):
            with self.assertRaises(ValueError):
                overlay_bbox(invalid, "a", "b")

    def test_guard_uses_live_evidence(self):
        target = [list("abc"), list("def")]
        board = [list("aac"), list("deg")]
        cells = [dict(r=1, c=2, expected="f", actual="g"),
                 dict(r=0, c=1, expected="b", actual="a")]
        report = residual_check(board, target, cells)
        self.assertEqual((report["action"], report["cells_to_fix"]), ("fix", [[0, 1], [1, 2]]))
        self.assertEqual(residual_check(board, target, 2)["diff"], cells[::-1])
        submitted = []
        live = dict(board=target, target=target, tool_diff=[])
        self.assertTrue(Grounding.check(live)["can_submit"])
        for stale_board, evidence in ((board, cells), (board, []), (target, 2),
                                      (target, cells), (target, None),
                                      (board, [cells[0], dict(cells[1], expected="z")])):
            live.update(board=stale_board, tool_diff=evidence)
            with self.assertRaises(SubmissionBlocked) as caught:
                guarded_submit(lambda: live, lambda: submitted.append(True))
            self.assertFalse(caught.exception.report["can_submit"])
        self.assertFalse(submitted)
        live.update(board=target, tool_diff=0)
        guarded_submit(lambda: live, lambda: submitted.append(True))
        self.assertEqual(submitted, [True])
        for invalid in (False, -1, [cells[0]] * 2, [dict(cells[1], c=-1)]):
            with self.assertRaises(ValueError):
                residual_check(board, target, invalid)
        with self.assertRaises(ValueError):
            residual_check(board[:-1], target, [])


class DomainTests(unittest.TestCase):
    def test_global_support_and_cutoff(self):
        names = list("abcd")
        palette = ["blue", "red", "green"]
        clues = [dict(op="neq_const", var=v, value="green") for v in "ab"]
        clues += [dict(op="neq_var", a=x, b=y) for x, y in itertools.combinations("abc", 2)]
        clues.append(dict(op="eq_var", a="a", b="d"))
        # Pairwise filtering alone cannot force the third vertex here.
        valid = [(a, b, c, d) for a, b, c, d in itertools.product(palette, repeat=4)
                 if a != "green" and b != "green" and len({a, b, c}) == 3 and a == d]
        supports = {v: {row[i] for row in valid} for i, v in enumerate(names)}
        result = solve_domains(names, palette, clues)
        self.assertTrue(result["exact"])
        self.assertEqual({v: set(vals) for v, vals in result["domains"].items()}, supports)
        limited = solve_domains(names, palette, clues, max_nodes=2)
        self.assertFalse(limited["exact"])
        self.assertEqual(limited["status"], "unknown")
        self.assertTrue(all(supports[v] <= set(limited["domains"][v]) for v in names))

    def test_unsatisfiable_and_invalid(self):
        names = list("abcd")
        odd_cycle = [dict(op="neq_var", a=x, b=y) for x, y in itertools.combinations("abc", 2)]
        for clues in (odd_cycle, [dict(op="neq_var", a="a", b="a")]):
            result = solve_domains(names, [7, 8], clues)
            self.assertEqual(result["status"], "inconsistent")
            self.assertEqual(result["domains"], {v: [] for v in names})
        with self.assertRaises(ValueError):
            solve_domains(names, [7, 8], [dict(op="guess", var="a", value=8)])


class DurableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.json"
        self.scope = "trial/level"

    def store(self):
        return StateStore(self.path, self.scope)

    def bind(self, **callbacks):
        return Grounding(self.path, self.scope, **callbacks)

    def test_scoped_reopen_rollback_and_corruption(self):
        self.bind().remember("probes", {"seen": [0, "observed"]})
        local = self.bind().recall("probes")
        local["seen"].clear()
        self.assertEqual(self.bind().recall("probes")["seen"], [0, "observed"])
        store = self.store()
        original = self.path.read_bytes()
        def fail(data):
            data.clear()
            raise RuntimeError("cancel edit")
        with self.assertRaises(RuntimeError):
            store.update(fail)
        with self.assertRaises(ValueError):
            store.put("bad", float("nan"))
        with self.assertRaises(StateError):
            StateStore(self.path, "other-trial")
        self.assertEqual(self.path.read_bytes(), original)
        self.path.write_bytes(b"{")
        with self.assertRaises(StateError):
            self.store()
        self.assertEqual(self.path.read_bytes(), b"{")

    def test_incremental_domains_survive_reset(self):
        obs = dict(variables=["x", "y"], palette=[7, 8, 9],
                   clues=[dict(op="neq_var", a="x", b="y")])
        self.bind().domains(obs)
        obs["clues"] = [dict(op="eq_const", var="x", value=7)]
        for _ in range(2):
            result = self.bind().domains(obs)
            self.assertEqual(result["domains"], {"x": [7], "y": [8, 9]})
        self.assertEqual(self.bind().domains(obs, "independent")["domains"]["y"], [7, 8, 9])
        obs["clues"] = [dict(op="eq_const", var="y", value=7)]
        self.assertEqual(self.bind().domains(obs)["status"], "inconsistent")

    def test_search_cutoff_preserves_earlier_exclusions(self):
        obs = dict(variables=list("abc"), palette=[3, 5, 7],
                   clues=[dict(op="neq_var", a=x, b=y)
                          for x, y in itertools.combinations("abc", 2)] +
                         [dict(op="neq_const", var=v, value=7) for v in "ab"])
        exact = self.bind().domains(obs)
        self.assertEqual(exact["domains"]["c"], [7])
        obs["clues"] = [dict(op="neq_const", var="c", value=3)]
        limited = self.bind().domains(obs, max_nodes=1)
        self.assertEqual(limited["status"], "unknown")
        self.assertEqual(limited["domains"]["c"], [7])

    def test_lost_reply_in_batch_and_reset(self):
        world, ids = [], []
        def execute(action, request_id, timeout):
            self.assertTrue(0 < timeout <= 18)
            self.assertEqual(self.store().get("probes")["pending"]["id"], request_id)
            ids.append(request_id)
            world.append(action)
            return None if len(world) == 2 else world
        runner = MicroProbeRunner(self.store())
        output = runner.run(["first", "lost", "unused"], execute, lambda: world, max_actions=3)
        self.assertEqual(output["status"], "needs_recovery")
        self.assertEqual(output["completed"][0]["after"], ["first"])
        self.assertEqual(self.bind().probe("duplicate")["status"], "needs_recovery")
        self.assertEqual(world, ["first", "lost"])
        with self.assertRaises(StateError):
            self.bind().submit()
        result = self.bind(observe=lambda: world, settle=lambda _: "unknown").probe("duplicate")
        self.assertEqual((result["status"], result["after"]), ("reconciled", world))
        recovered = self.bind().resume()
        self.assertEqual(recovered["status"], "idle")
        self.assertEqual(recovered["last"]["id"], result["id"])
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(len(self.store().get("probes")["history"]), 2)

    def test_timeout_before_mutation_requires_receipt(self):
        count = []
        def interrupted(action, request_id, timeout):
            count.append(request_id)
            raise TimeoutError
        g = self.bind(observe=lambda: 0, execute=interrupted, settle=lambda _: "unknown")
        self.assertEqual(g.probe("step")["error"], "TimeoutError")
        self.assertEqual(g.probe("step")["status"], "needs_receipt")
        self.assertEqual(len(count), 1)
        result = self.bind(observe=lambda: 0, settle=lambda _: "not_applied").resume()
        self.assertEqual(result["execution"], "not_applied")
        self.assertEqual(result["id"], count[0])

    def test_process_dies_after_mutation(self):
        world = self.path.with_name("world.txt")
        world.write_text("before", encoding="utf-8")
        child = """
import os, sys
from pathlib import Path
from teacher_artifact import Grounding
world = Path(sys.argv[3])
def act(action, request_id, timeout):
    world.write_text(action, encoding="utf-8")
    os._exit(17)
g = Grounding(sys.argv[1], sys.argv[2], observe=lambda: world.read_text(encoding="utf-8"), execute=act)
g.probe("after")
"""
        proc = subprocess.run([sys.executable, "-B", "-c", child, str(self.path),
                               self.scope, str(world)], cwd=Path(__file__).resolve().parent,
                              timeout=8, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 17, proc.stderr)
        result = self.bind(observe=lambda: world.read_text(encoding="utf-8"),
                           settle=lambda _: "unknown").resume()
        self.assertEqual((result["before"], result["after"]), ("before", "after"))
        self.assertIsNone(self.store().get("probes")["pending"])

    def test_budget_stops_before_dispatch(self):
        runner = MicroProbeRunner(self.store())
        clock = iter([0.0, 0.5, 4.2])
        result = runner.run(["step"], lambda *_: self.fail("late dispatch"), lambda: 1,
                            budget_seconds=5, reserve_seconds=1, clock=clock.__next__)
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["cancelled"]["execution"], "not_applied")
        self.assertIsNone(runner.snapshot()["pending"])

    def test_cycle_closure_includes_confirmed_recovery(self):
        symbols, calls = ["north", "west", "south"], []
        def read():
            return {"bearing": symbols[len(calls) % len(symbols)]}
        def execute(action, request_id, timeout):
            calls.append(request_id)
            return None if len(calls) == 2 else read()
        def step(goal, trusted=True):
            g = self.bind(observe=read, execute=execute,
                          settle=lambda i: "applied" if i in calls else None,
                          deterministic=lambda a, f: trusted)
            return g.probe("turn", goal, "bearing")["status"]
        self.assertEqual(step(symbols[0]), "at_target")
        self.assertEqual(step("absent"), "ok")
        self.assertEqual(step("absent"), "needs_recovery")
        self.assertEqual(step("absent"), "reconciled")
        self.assertEqual(step("absent"), "ok")
        self.assertEqual(step("absent"), "unreachable")
        self.assertEqual(len(calls), len(symbols))
        self.assertEqual(step(symbols[1]), "ok")
        self.assertEqual(step("absent", trusted=False), "ok")
        history = self.store().get("probes")["history"]
        history.append(dict(history[0], after={"bearing": "new"}))
        self.assertIsNone(cycle_reachable(history, "turn", read(), "absent", field="bearing"))

    def test_bound_submission(self):
        live = {"board": [[0]], "target": [[0]], "tool_diff": []}
        g = self.bind(observe=lambda: live, submit=lambda: "sent")
        self.assertEqual(g.submit(), "sent")
        live["tool_diff"] = 1
        with self.assertRaises(SubmissionBlocked):
            g.submit()


if __name__ == "__main__":
    unittest.main(verbosity=2)
