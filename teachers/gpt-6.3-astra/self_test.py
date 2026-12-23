"""Run with python self_test.py. Only synthetic inputs and a temporary database."""

from itertools import combinations, product
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import teacher_artifact as g

HERE = Path(__file__).resolve().parent


class GroundingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "state.sqlite"

    def reopen(self, scope="trial"):
        return g.Store(self.db, scope)

    def test_scoped_storage_and_failed_write(self):
        s = self.reopen()
        note = {"why": ["seen", "contact"]}
        s.put("probe", note)
        note.clear()
        with self.assertRaises(ValueError):
            s.put("probe", float("nan"))
        self.assertEqual(self.reopen().get("probe")["why"], ["seen", "contact"])
        self.assertIsNone(s.progress())
        self.assertIsNone(self.reopen("other").get("probe"))

    def test_each_contact_edge_and_decoys(self):
        for h, w in ((2, 5), (5, 3)):
            for axis, end in product(range(2), (False, True)):
                margin = 2
                grid = [["."] * (w + 2*margin) for _ in range(h + 2*margin)]
                grid[0][0], grid[-1][-1], grid[0][-1] = "B", "!", "D"
                edge = (h, w)[axis] - 1 if end else 0
                for r, c in product(range(h), range(w)):
                    on_edge = (r, c)[axis] == edge
                    grid[r+margin][c+margin] = ("!" if on_edge else "B")
                result = self.reopen().ground(dict(grid=grid, body_color="B", overlay_color="!"))
                self.assertEqual(result, dict(top=margin, left=margin, height=h, width=w))

    def test_box_ambiguity_anchor_and_missing_body(self):
        grid = [list("oB..B!")]
        with self.assertRaises(ValueError):
            g.overlay_bbox(grid, "B", ["o", "!"])
        box = g.overlay_bbox(grid, "B", ["o", "!"], anchor=[0, len(grid[0])-1])
        self.assertEqual(box["left"], len(grid[0])-box["width"])
        self.assertEqual(box["width"], 2)
        with self.assertRaises(ValueError):
            g.overlay_bbox([["!"]], "B", "!")

    def test_residual_gate_requires_agreement(self):
        goal = [list("abc"), list("def")]
        board = [row[::-1] for row in goal]
        changes = g.diff(board, goal)
        self.assertEqual(len(changes), 2 * len(goal))
        fix = self.reopen().ground(dict(board=board, target=goal, tool_diff=changes[::-1]))
        self.assertEqual(fix["action"], "fix")
        self.assertEqual(g.residual(board, goal, len(changes)), fix)
        for r, c in fix["cells_to_fix"]:
            board[r][c] = goal[r][c]
        self.assertEqual(board, goal)
        for stale in (changes, len(changes), None, False):
            self.assertEqual(g.residual(board, goal, stale)["action"], "reobserve")
        self.assertEqual(g.residual(board, goal, [])["action"], "submit")

    def test_inconsistent_diffs_block_action(self):
        goal, board = [list("ab")], [list("ba")]
        changes = g.diff(board, goal)
        for stale in ([], 0, [changes[0]] * 2, [dict(d, expected="?") for d in changes]):
            self.assertEqual(g.residual(board, goal, stale)["action"], "reobserve")
        for bad in ([], [[]], [list("a")], [["a"], ["b", "c"]]):
            with self.assertRaises(ValueError):
                g.residual(bad, goal, [])

    def test_host_blocks_a_stale_match(self):
        goal = [list("ok")]
        obs = dict(board=goal, target=goal, tool_diff=[])
        self.assertEqual(self.reopen().ground(obs)["action"], "submit")
        obs["board"] = [list("no")]
        self.assertEqual(g.guarded_submit(lambda: obs, self.fail)["action"], "reobserve")
        obs["tool_diff"] = g.diff(obs["board"], goal)
        self.assertEqual(g.guarded_submit(lambda: obs, self.fail)["action"], "fix")
        obs.update(board=goal, tool_diff=[])
        sent = []
        result = g.guarded_submit(lambda: obs, lambda: sent.append("accepted"))
        self.assertIn("reply", result)
        self.assertEqual(sent, ["accepted"])

    def test_relation_survives_heap_reset_and_duplicate_evidence(self):
        names, colors = ["p", "q", "r"], ["red", "blue", "gold"]
        links = [dict(op="eq_var", a="p", b="q"), dict(op="neq_var", a="q", b="r")]
        self.assertEqual(self.reopen().narrow(names, colors, links)["domains"]["r"], colors)
        new = [dict(op="eq_const", var="p", value=colors[-1])]
        for clues in (new, links + new, []):
            result = self.reopen().ground(dict(variables=names, palette=colors, clues=clues))
            self.assertEqual(result["domains"], {"p": colors[-1:], "q": colors[-1:], "r": colors[:-1]})
        bad = [dict(op="eq", var="r", value=colors[-1])]
        self.assertFalse(self.reopen().narrow(names, colors, bad)["consistent"])

    def test_joint_support_against_complete_assignments(self):
        names, colors = ["a", "b", "c"], ["red", "blue", "green"]
        edges = list(combinations(names, 2))
        # All labelled triangles, including redundant edges and contradictions.
        for ops in product(("eq", "neq", None), repeat=len(edges)):
            clues = [dict(op="neq_const", var=v, value=colors[-1]) for v in names[:-1]]
            clues += [dict(op=op, a=a, b=b) for (a, b), op in zip(edges, ops) if op]
            support = {v: set() for v in names}
            for assignment in product(colors, repeat=len(names)):
                if colors[-1] in assignment[:-1]:
                    continue
                values = dict(zip(names, assignment))
                if all(op is None or (values[a] == values[b]) == (op == "eq")
                       for (a, b), op in zip(edges, ops)):
                    for v in names:
                        support[v].add(values[v])
            got = g.allowed_domains(names, colors, clues)
            self.assertEqual({v: set(xs) for v, xs in got.items()}, support, ops)
        odd = [dict(op="neq_var", a=a, b=b) for a, b in edges]
        self.assertFalse(any(g.allowed_domains(names + ["free"], colors[:-1], odd).values()))

    def test_recover_missing_replies_without_replaying(self):
        live, calls = list("xab"), []
        targets = list("xdc")

        def step(i):
            calls.append(i)
            live[i] = chr(ord(live[i]) + 1)
            if len(calls) == 1:
                return None
            if len(calls) == 2:
                raise TimeoutError
            return live[i]

        for _ in range(6):
            result = self.reopen().ground({"targets": targets}, observe=live.copy, step=step, limit=2)
            if result["status"] != "more":
                break
        self.assertEqual(result["status"], "goal")
        self.assertEqual(result["moves"], len(calls))
        self.assertEqual(result["recovered"], 2)
        self.assertEqual(live, targets)
        self.assertEqual(len(calls), 4)
        self.reopen().probe(targets, live.copy, self.fail)

    def test_hard_exit_between_mutation_and_checkpoint(self):
        # A separate interpreter writes the simulated world, then dies without
        # returning a reply or unwinding the runner. Only the database survives.
        child = """
import os, sys
from teacher_artifact import Store
s = Store(sys.argv[1], 'trial')
def step(i):
    s.put('external', ['arrived'])
    os._exit(17)
s.probe(['arrived'], lambda: ['start'], step)
"""
        proc = subprocess.run([sys.executable, "-B", "-c", child, str(self.db)],
                              cwd=HERE, capture_output=True, timeout=8)
        self.assertEqual(proc.returncode, 17, proc.stderr)
        s = self.reopen()
        self.assertIsNotNone(s.progress()["pending"])
        result = s.probe(["arrived"], lambda: s.get("external"), self.fail)
        self.assertEqual((result["status"], result["moves"], result["recovered"]), ("goal", 1, 1))
        self.assertIsNone(self.reopen().progress()["pending"])

    def test_unknown_outcome_and_drift_block_dispatch(self):
        live = ["idle"]
        def run(step, **opts):
            return self.reopen().probe(["next"], live.copy, step, **opts)

        self.assertEqual(run(lambda i: None)["status"], "uncertain")
        self.assertEqual(run(self.fail)["status"], "uncertain")
        self.assertEqual(run(self.fail, retry_unchanged=True, limit=0)["status"], "more")
        live[0] = "external"
        self.assertEqual(run(self.fail)["status"], "drift")

    def test_failed_reobservation_preserves_intent(self):
        frames = iter([["before"], None])
        result = self.reopen().probe(["after"], lambda: next(frames), lambda _: None)
        self.assertEqual(result["status"], "more")
        self.assertIsNotNone(self.reopen().progress()["pending"])
        done = self.reopen().probe(["after"], lambda: ["after"], self.fail)
        self.assertEqual((done["status"], done["recovered"]), ("goal", 1))
        with self.assertRaises(ValueError):
            self.reopen().probe(["different"], lambda: ["after"], self.fail)

    def test_bound_and_cycle_proof_survive_reopen(self):
        symbols, calls = ["day", "night", "dawn"], []
        def observe():
            return [symbols[len(calls) % len(symbols)]]

        def step(i):
            calls.append(i)
            return observe()[i]

        def run(**opts):
            return self.reopen().probe(["absent"], observe, step, **opts)

        with patch.object(g, "monotonic", side_effect=[0, 0, 6]):
            self.assertEqual(run(seconds=5)["status"], "more")
        self.assertFalse(calls)
        self.assertIsNone(self.reopen().progress()["pending"])
        for count in range(1, len(symbols)+1):
            result = run(limit=1)
            self.assertEqual(len(calls), count)
        self.assertEqual(result["status"], "unreachable")
        self.assertEqual(run()["status"], "unreachable")
        self.assertEqual(len(calls), len(symbols))


if __name__ == "__main__":
    unittest.main(verbosity=2)
