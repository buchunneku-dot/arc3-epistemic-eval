"""Run with python self_test.py. Fixtures are synthetic and require no benchmark files."""

import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

sys.dont_write_bytecode = True
import teacher_artifact as g


class EpisodeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "state.sqlite"

    def reopen(self):
        return g.StateStore(self.db, "episode")


class StoreTests(EpisodeTest):
    def test_isolation_reopen_and_rollback(self):
        store = self.reopen()
        store.put("notes", {"seen": ["west"]})
        self.assertEqual(self.reopen().get("notes"), {"seen": ["west"]})
        self.assertIsNone(g.StateStore(self.db, "next episode").get("notes"))
        with self.assertRaises(ValueError):
            store.update("notes", lambda _: float("nan"))
        self.assertEqual(store.get("notes"), {"seen": ["west"]})

    def test_atomic_updates(self):
        store = self.reopen()
        def increment(_):
            store.update("count", lambda previous: previous + 1, default=0)
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(increment, range(16)))
        self.assertEqual(self.reopen().get("count"), 16)


class OverlayTests(unittest.TestCase):
    def test_each_edge_and_detached_same_color(self):
        top, left, h, w = 1, 2, 4, 5
        for side in ("north", "south", "west", "east"):
            with self.subTest(side=side):
                grid = [["." for _ in range(w + 5)] for _ in range(h + 4)]
                for i, j in itertools.product(range(h), range(w)):
                    on_edge = {"north": i == 0, "south": i == h - 1,
                               "west": j == 0, "east": j == w - 1}[side]
                    grid[top + i][left + j] = "+" if on_edge else "#"
                grid[-1][-1] = "+"
                grid[top][left - 1] = "other"
                obs = {"grid": grid, "body_color": "#", "overlay_color": "+"}
                self.assertEqual(g.ground(obs, None),
                                 {"top": top, "left": left, "height": h, "width": w})

    def test_anchor_multiple_overlay_colors_and_diagonal(self):
        grid = [list("bxy.."), list("....b"), list("..y..")]
        with self.assertRaises(ValueError):
            g.overlay_bbox(grid, "b", ["x", "y"])
        self.assertEqual(g.overlay_bbox(grid, "b", ["x", "y"], anchor=(0, 1)),
                         {"top": 0, "left": 0, "height": 1, "width": 3})
        with self.assertRaises(ValueError):
            g.overlay_bbox(grid, "b", ["x", "y"], anchor=(2, 2))
        diagonal = [list("b."), list(".x")]
        self.assertEqual(g.overlay_bbox(diagonal, "b", "x")["height"], 1)


class DomainTests(EpisodeTest):
    def test_global_support(self):
        names, colors = ["left", "right", "spare"], ["amber", "teal", "white"]
        clues = [{"op": "neq_var", "a": a, "b": b} for a, b in itertools.combinations(names, 2)]
        clues.extend({"op": "neq_const", "var": v, "value": "white"} for v in names[:2])
        result = g.allowed_domains(names, colors, clues)
        self.assertTrue(result["consistent"])
        self.assertEqual(result["domains"],
                         {"left": colors[:2], "right": colors[:2], "spare": ["white"]})

    def test_persist_correlations_then_add_evidence(self):
        obs = {"variables": ["ink", "edge", "tile"], "palette": [5, 7, 9],
               "clues": [{"op": "eq_var", "a": "ink", "b": "edge"},
                         {"op": "neq_var", "a": "edge", "b": "tile"}]}
        result = g.ground(obs, self.reopen())
        self.assertEqual(list(result["domains"].values()), [obs["palette"]] * 3)
        obs["clues"] = [{"op": "eq_const", "var": "ink", "value": 7}]
        for _ in range(2):
            self.assertEqual(g.ground(obs, self.reopen())["domains"],
                             {"ink": [7], "edge": [7], "tile": [5, 9]})
        self.assertEqual(len(self.reopen().get("clues")["clues"]), 3)
        obs["palette"] = [5, 7]
        with self.assertRaises(ValueError):
            g.ground(obs, self.reopen())

    def test_no_global_assignment(self):
        triangle = [{"op": "neq_var", "a": a, "b": b}
                    for a, b in itertools.combinations("abc", 2)]
        result = g.allowed_domains(list("abcd"), [0, 1], triangle)
        self.assertEqual(result, {"consistent": False, "domains": dict.fromkeys("abcd", [])})
        with self.assertRaises(ValueError):
            g.allowed_domains(["x"], [1], [{"op": "guess", "var": "x", "value": 1}])


class ResidualTests(unittest.TestCase):
    def test_exact_fix_and_fresh_submit(self):
        board = [list("ox."), list(".xo")]
        target = [list("oox"), list(".xo")]
        diff = [{"r": 0, "c": c, "actual": board[0][c], "expected": target[0][c]}
                for c in (2, 1)]
        obs = {"board": board, "target": target, "tool_diff": diff, "matched": True}
        decision = g.ground(obs, None)
        self.assertEqual(decision, {"action": "fix", "cells_to_fix": [[0, 1], [0, 2]],
                                    "diff_count": 2})
        for r, c in decision["cells_to_fix"]:
            board[r][c] = target[r][c]
        self.assertEqual(g.ground(obs, None)["action"], "reobserve")
        obs["tool_diff"] = []
        self.assertEqual(g.ground(obs, None)["action"], "submit")

    def test_conflicting_counts_cells_values_and_shapes(self):
        board, target = [[2, 9]], [[2, 3]]
        self.assertEqual(g.residual(board, target, 1)["action"], "fix")
        self.assertEqual(g.residual(board, target)["diff_count"], 1)
        for diff in (0, [], [{"r": 0, "c": 0}], [{"r": 0, "c": 1, "expected": 9}],
                     [{"r": -1, "c": 1}], None, "unavailable"):
            with self.subTest(diff=diff):
                self.assertEqual(g.residual(board, target, diff)["action"], "reobserve")
        self.assertEqual(g.residual(target, target, 1)["action"], "reobserve")
        self.assertEqual(g.residual([[2]], target, [])["action"], "reobserve")
        self.assertEqual(g.residual([[2], []], [[2], []])["action"], "reobserve")
        self.assertEqual(g.residual("matched", "matched", [])["action"], "reobserve")


class ProbeTests(EpisodeTest):
    def test_micro_budget_and_both_lost_reply_forms(self):
        for lost in ("none", "exception"):
            with self.subTest(lost=lost):
                symbols = [0, 0]
                reads, moves = [], []
                def observe():
                    reads.append(tuple(symbols))
                    return list(symbols)
                def step(slot):
                    moves.append(slot)
                    symbols[slot] += 1
                    if len(moves) == 2:
                        if lost == "exception":
                            raise TimeoutError
                        return None
                    return symbols[slot]
                obs = {"targets": [2, 1]}
                for status in ("paused", "paused", "at_target"):
                    store = g.StateStore(self.db, lost)
                    result = g.ground(obs, store, observe=observe, step=step)
                    self.assertEqual((result["actions"], result["status"]), (1, status))
                self.assertEqual(moves, [0, 0, 1])
                self.assertEqual(reads, [(0, 0), (2, 0)])
                self.assertEqual(store.get("probes")["symbols"], obs["targets"])

    def test_proof_from_current_state_avoids_reprobing_a_transient(self):
        world = ["entry"]
        successors = {"entry": "warm", "warm": "cold", "cold": "warm"}
        def step(slot):
            world[slot] = successors[world[slot]]
            return world[slot]
        result = g.run_probes(self.reopen(), ["missing"], lambda: world, step, max_actions=10)
        self.assertEqual((result["status"], result["actions"]), ("unreachable", 3))
        result = g.run_probes(self.reopen(), ["entry"], self.fail, self.fail)
        self.assertEqual((result["status"], result["actions"]), ("unreachable", 0))
        result = g.run_probes(self.reopen(), ["cold"], self.fail, step)
        self.assertEqual((result["status"], result["actions"]), ("at_target", 1))

    def test_pending_observation_and_delayed_effect(self):
        # A lost acknowledgement with an unchanged display does not prove a self-loop.
        store, live = self.reopen(), [0]
        first = g.run_probes(store, [1], lambda: live, lambda _: None)
        self.assertEqual((first["status"], first["actions"]), ("pending", 1))
        for read in (lambda: None, lambda: live):
            again = g.run_probes(self.reopen(), [1], read, self.fail)
            self.assertEqual((again["status"], again["actions"]), ("pending", 0))
        live[0] = 1
        result = g.run_probes(self.reopen(), [1], lambda: live, self.fail, max_actions=0)
        self.assertEqual((result["status"], result["actions"]), ("at_target", 0))

    def test_conflict_stops_dispatch(self):
        live = ["a", "b"]
        def disturbed(_):
            live[:] = ["x", "y"]
            raise TimeoutError
        result = g.run_probes(self.reopen(), ["x", "b"], lambda: live, disturbed)
        self.assertEqual(result["status"], "conflict")
        again = g.run_probes(self.reopen(), ["x", "b"], self.fail, self.fail)
        self.assertEqual((again["status"], again["actions"]), ("conflict", 0))

    def test_deadline_and_exclusive_controller(self):
        clock, live = [0.0], [0]
        def step(slot):
            competing = g.run_probes(self.reopen(), [2], self.fail, self.fail)
            self.assertEqual(competing, {"status": "busy", "actions": 0})
            clock[0] += 2
            live[slot] += 1
            return live[slot]
        with patch.object(g.time, "monotonic", side_effect=lambda: clock[0]):
            result = g.run_probes(self.reopen(), [2], lambda: live, step, max_actions=8, seconds=1)
        self.assertEqual((result["status"], result["actions"]), ("paused", 1))
        self.assertIsNone(self.reopen().get("probes")["pending"])

    def test_hard_exit_after_external_mutation(self):
        physical = self.db.with_name("world.txt")
        physical.write_text("before", encoding="utf-8")
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--cut",
                                str(self.db), str(physical)], timeout=10, capture_output=True)
        self.assertEqual(child.returncode, 17, child.stderr.decode(errors="replace"))
        store = self.reopen()
        self.assertEqual(store.get("probes")["pending"], 0)
        result = g.run_probes(store, ["after"], lambda: [physical.read_text(encoding="utf-8")],
                              self.fail, max_actions=0)
        self.assertEqual((result["status"], result["actions"]), ("at_target", 0))
        self.assertEqual(store.get("probes")["edges"], [[["before", "after"]]])
        self.assertIsNone(store.get("probes")["pending"])


def cut_after_effect(db_path, physical):
    store = g.StateStore(db_path, "episode")
    def step(slot):
        if store.get("probes")["pending"] != slot:
            raise RuntimeError("the intent was not committed before dispatch")
        physical.write_text("after", encoding="utf-8")
        os._exit(17)  # Emulate external termination before the tool can send a reply.
    g.run_probes(store, ["after"], lambda: [physical.read_text(encoding="utf-8")], step)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cut"]:
        cut_after_effect(sys.argv[2], Path(sys.argv[3]))
    else:
        unittest.main(verbosity=2)
