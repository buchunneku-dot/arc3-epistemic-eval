"""Offline sanity check for the standalone evaluation suite (stdlib only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

from .evaluate import compare, game_score
from .scheduler import value as dprime_value

ROOT = Path(__file__).resolve().parent.parent


def main():
    splits = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
    baseline = json.loads((ROOT / "baselines" / "public_m2_calibration.json").read_text(encoding="utf-8"))
    noise = json.loads((ROOT / "baselines" / "calibration_noise.json").read_text(encoding="utf-8"))

    games = baseline["candidate"]["games"]
    assert set(games) == set(splits["full"]), "Baseline games must match splits.json full set"
    assert len(splits["development"]) == 15 and len(splits["acceptance"]) == 10
    assert set(splits["development"]).isdisjoint(splits["acceptance"])
    assert baseline["candidate"]["trial_count"] == 100
    assert baseline["candidate"]["errors"] == []

    # Recompute macro mean directly from per-game averages
    macro_mean = statistics.mean(g["mean_score"] for g in games.values())
    assert abs(macro_mean - baseline["candidate"]["mean_score"]) < 1e-9

    # Check scorer edge cases and scheduler monotonicity on actions spent
    assert math.isclose(game_score([10, 10, 10], [1, 0, 0], 1), 100 / 6, rel_tol=1e-12)
    assert dprime_value(1, 0, 0, 30000, 7) > dprime_value(1, 100, 100000, 30000, 7)

    # Confirm calibration archives cannot trigger promotion
    promo_check = compare(baseline["candidate"], baseline["candidate"], splits["acceptance"])
    assert promo_check["decision"] == "HOLD"

    print(json.dumps({
        "status": "OK",
        "full_games": len(splits["full"]),
        "baseline_origin": baseline["candidate"]["manifest"]["origin"],
        "baseline_macro_mean": round(macro_mean, 4),
        "first2_vs_last2_delta": round(noise["same_version_first_two_vs_last_two_mean_delta"], 4),
        "same_version_95_ci": [round(x, 2) for x in noise["same_version_game_cluster_95_ci"]],
        "archive_promotion_guard": promo_check["decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
