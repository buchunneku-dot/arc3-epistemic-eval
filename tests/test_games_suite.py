from games_suite.palette import ACT_CLICK, ACT_UNDO
from games_suite.registry import GAME_CLASSES, list_games
from games_suite.verify_suite import verify


def test_twenty_original_games_registered():
    games = list_games()
    assert len(games) == 20
    assert {g["id"] for g in games} == {f"g{i:02d}" for i in range(1, 21)}
    assert all(g["levels"] == 6 for g in games)


def test_all_frames_are_64x64_in_palette_range():
    for cls in GAME_CLASSES:
        g = cls(seed=42)
        frame = g.render()
        assert len(frame) == 64
        assert all(len(row) == 64 for row in frame)
        assert all(0 <= v <= 15 for row in frame for v in row)


def test_all_games_solvable_across_dev_and_eval_seeds():
    res = verify((0, 1, 1000), check_random=False)
    assert res["all_ok"] is True, res["games"]


def test_new_games_play_through_all_six_levels():
    # Unlike the per-level verifier, keep the same instance across clears
    # and require every returned action, including the last, to count.
    for cls in GAME_CLASSES[10:]:
        game = cls(seed=1)
        solver = cls(seed=0)
        previous = 0
        for idx in range(6):
            assert game.level_idx == idx and not game._is_cleared()
            plan = solver.solve_level(idx, game.seed)
            assert previous < len(plan) <= game.level_budget
            previous = len(plan)

            initial = game.render()
            game.step(*plan[0])
            assert game.render()[5:] != initial[5:]
            game.step(ACT_UNDO)
            assert game.render()[5:] == initial[5:]
            assert game.reset_level() == initial

            for action, x, y in plan:
                assert action in cls.available_actions
                if action == ACT_CLICK:
                    assert 0 <= x < 64 and 5 <= y < 64
                else:
                    assert x is None and y is None
                assert len(game.cleared) == idx
                before = game.total_actions
                game.step(action, x, y)
                assert game.total_actions == before + 1
            assert len(game.cleared) == idx + 1
            assert game.cleared[-1]["actions"] == len(plan)
        assert game.state_name == "WIN"
