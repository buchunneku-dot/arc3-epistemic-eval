import json
from pathlib import Path
import random

import pytest

from eval.evaluate import compare, game_score, summarize
from eval.runtime import detect_gateway_mode, validate_records, wait_for_model
from eval.scheduler import value as dprime_value

ROOT = Path(__file__).resolve().parent.parent


def test_official_scorer_parity_randomized():
    arc_scorecard = pytest.importorskip("arc_agi.scorecard")
    rng = random.Random(20261024)
    for _ in range(2000):
        n = rng.randint(1, 10)
        baselines = [rng.randint(1, 250) for _ in range(n)]
        actions = [rng.randint(0, 2000) for _ in range(n)]
        completed = rng.randint(0, n)
        official = arc_scorecard.EnvironmentScoreCalculator()
        for index in range(n):
            official.add_level(index + 1, index < completed, actions[index], baselines[index])
        assert game_score(baselines, actions, completed) == pytest.approx(official.to_score().score)


def test_incomplete_levels_keep_full_denominator_and_cap():
    assert game_score([10, 10, 10], [1, 0, 0], 1) == pytest.approx(100 / 6)
    assert game_score([10], [20], 1) == 25
    assert game_score([10], [0], 1) == 0


def test_splits_and_calibration_baseline_integrity():
    splits = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
    baseline = json.loads((ROOT / "baselines" / "public_m2_calibration.json").read_text(encoding="utf-8"))
    assert len(splits["development"]) == 15
    assert len(splits["acceptance"]) == 10
    assert set(splits["development"]).isdisjoint(splits["acceptance"])
    assert set(splits["development"]) | set(splits["acceptance"]) == set(splits["full"])
    assert set(baseline["candidate"]["games"]) == set(splits["full"])
    assert baseline["candidate"]["trial_count"] == 100
    assert baseline["candidate"]["errors"] == []


def test_missing_duplicate_and_crashed_runs_are_not_success():
    record = dict(game_id="g", trial=0, state="gave_up", solver_note=None)
    assert not validate_records([record], ["g"], 1)
    assert validate_records([record, record], ["g"], 1)
    assert validate_records([record], ["g", "missing"], 1)
    assert validate_records([dict(record, state="crashed")], ["g"], 1)


def test_gateway_mode_detection():
    def missing(host):
        raise OSError("no sidecar")

    assert detect_gateway_mode({"ARC3_FORCE_GATEWAY": "true"}, missing) == (True, "explicit_gateway_override")
    assert detect_gateway_mode({}, lambda host: "10.0.0.1") == (True, "gateway_dns")
    assert detect_gateway_mode({}, missing) == (False, "offline_no_gateway")


def example_summary(delta):
    manifest = {
        k: "fixed"
        for k in [
            "model",
            "hardware",
            "context_window",
            "eval_seconds_per_job",
            "split_hash",
            "profile",
            "solve_budget_seconds",
        ]
    }
    manifest["status"] = "finished"
    games = {
        f"g{i}": {
            "mean_score": 5 + delta,
            "passes": 3,
            "trial_scores": {str(j): 5 + delta for j in range(3)},
        }
        for i in range(10)
    }
    return dict(manifest=manifest, errors=[], games=games)


def test_promotion_requires_independent_games_and_comparable_budget():
    a, b = example_summary(0), example_summary(1)
    assert compare(a, b, list(a["games"]), samples=1000)["decision"] == "PROMOTE"
    b["manifest"]["hardware"] = "different"
    assert compare(a, b, list(a["games"]), samples=1000)["decision"] == "HOLD"
    b["manifest"]["hardware"] = a["manifest"]["hardware"]
    b["manifest"]["solve_budget_seconds"] = "shortened by startup"
    assert compare(a, b, list(a["games"]), samples=1000)["decision"] == "HOLD"


def test_concentrated_gain_and_identical_scores_do_not_promote():
    a, b = example_summary(0), example_summary(0)
    assert compare(a, b, list(a["games"]), samples=1000)["decision"] == "HOLD"
    b["games"]["g0"]["mean_score"] = 55
    assert compare(a, b, list(a["games"]), samples=1000)["decision"] == "HOLD"


def test_different_telemetry_or_adapter_versions_do_not_promote():
    for key in ("adoption_metric", "teacher_adapter"):
        a, b = example_summary(0), example_summary(1)
        b["manifest"][key] = "v2"
        result = compare(a, b, list(a["games"]), samples=1000)
        assert result["decision"] == "HOLD"
        assert any(key in reason for reason in result["reasons"])


def test_summarize_rejects_empty_and_bad_inputs():
    with pytest.raises(ValueError):
        summarize({"manifest": {}, "records": []})
    with pytest.raises(ValueError):
        game_score(None, [1], 1)
    with pytest.raises(ValueError):
        game_score([10], [-1], 1)
    with pytest.raises(ValueError):
        game_score([float("nan")], [1], 1)


def test_scheduler_monotone_in_spend():
    fresh = dprime_value(1, 0, 0, 30000, 7)
    spent = dprime_value(1, 60, 120000, 30000, 7)
    assert fresh > spent > 0


def test_model_readiness_blocks_until_healthy_and_fails_closed():
    class Process:
        returncode = None

        def poll(self):
            return self.returncode

    proc = Process()
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    options = dict(timeout=12, clock=lambda: now[0], sleep=sleep, report=lambda s: None)
    assert wait_for_model(proc, "unused", probe=lambda: now[0] >= 6, **options) == 6
    with pytest.raises(RuntimeError, match="timed out"):
        wait_for_model(proc, "unused", probe=lambda: False, **options)
    proc.returncode = 1
    with pytest.raises(RuntimeError, match="exited"):
        wait_for_model(proc, "unused", probe=lambda: True, **options)
