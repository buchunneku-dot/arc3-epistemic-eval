"""Model-agnostic scoring and paired game-cluster bootstrap comparison.

Standard library only. Local evaluation scores diagnose agent behavior and are
not leaderboard forecasts or proof of unseen-mechanism generalization.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

from .runtime import validate_records, write_json


def game_score(baselines, actions, completed):
    """Compute official ARC-AGI-3 level-weighted RHAE score for one game run."""
    if not baselines or any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in baselines):
        raise ValueError("Missing or invalid human baselines; cannot score this run")
    n = len(baselines)
    if not isinstance(completed, int) or not 0 <= completed <= n:
        raise ValueError("Invalid completed-level count")
    if len(actions) != n or any(not isinstance(a, (int, float)) or a < 0 or not math.isfinite(a) for a in actions):
        raise ValueError("Invalid per-level action vector")
    total = sum(range(1, n + 1))
    scores = [
        min(115.0, (b / a) ** 2 * 100) if i < completed and a > 0 else 0.0
        for i, (b, a) in enumerate(zip(baselines, actions))
    ]
    weighted = sum((i + 1) * score for i, score in enumerate(scores)) / total
    cap = sum(i + 1 for i, score in enumerate(scores) if score > 0) / total * 100
    return min(weighted, cap)


def load_records(path):
    """Load either schema_version=1 evaluation JSON or a TAAF benchmark.json."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if "records" in data:
        return data
    if "game_runs" not in data:
        raise ValueError("Expected schema_version=1 results JSON or TAAF benchmark.json")
    counts, records = defaultdict(int), []
    for run in data["game_runs"]:
        game = run["game_id"]
        history = run.get("history", [])
        records.append({
            "game_id": game,
            "trial": counts[game],
            "number_of_levels": run["number_of_levels"],
            "base_actions_per_level": run.get("base_actions_per_level"),
            "actions_per_level": run["actions_per_level"],
            "levels_completed": run["levels_completed"],
            "reported_score": run.get("final_score"),
            "state": run["state"],
            "tokens": run.get("final_generated_tokens") or sum(h.get("generated_tokens", 0) for h in history),
            "wallclock_seconds": run.get("final_wallclock_seconds"),
            "solver_note": run.get("solver_note"),
        })
        counts[game] += 1
    return {
        "manifest": {
            "origin": "external_TAAF_archive",
            "quality": "calibration_only",
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        "records": records,
    }


def summarize(data, expected_games=None, expected_passes=None):
    """Aggregate trial records equally weighted by game, flagging integrity errors."""
    records = data["records"]
    if not records:
        raise ValueError("No game results; empty or placeholder files are not evaluation")
    grouped = defaultdict(list)
    errors = []
    manifest = data.get("manifest", {})
    status = manifest.get("status")
    if status is not None and status != "finished":
        errors.append(f"run manifest is not finished: {status}")
    errors.extend(manifest.get("validation_errors") or [])
    if status is not None and not any(r.get("tokens", 0) > 0 for r in records):
        errors.append("owned run has no model-generated tokens")
    for run in records:
        if str(run["state"]).lower() in {"crashed", "playing", "not_started"}:
            errors.append(f"unfinished or crashed game {run['game_id']}")
        if run["number_of_levels"] != len(run["base_actions_per_level"] or []):
            raise ValueError("Level count does not match baseline vector")
        score = game_score(run["base_actions_per_level"], run["actions_per_level"], run["levels_completed"])
        reported = run.get("reported_score")
        if reported is not None and not math.isclose(score, float(reported), abs_tol=1e-7):
            errors.append(f"scorer mismatch {run['game_id']} trial={run['trial']}")
        grouped[run["game_id"]].append(dict(run, score=score))
    if expected_games is not None:
        errors.extend(validate_records(records, expected_games, expected_passes))
    else:
        keys = [(r["game_id"], r["trial"]) for r in records]
        if len(keys) != len(set(keys)):
            errors.append("duplicate game/trial results")
    games = {}
    for game, runs in sorted(grouped.items()):
        if any(r["base_actions_per_level"] != runs[0]["base_actions_per_level"] for r in runs):
            errors.append(f"mixed environment baselines for {game}")
        scores = [r["score"] for r in runs]
        games[game] = {
            "mean_score": statistics.mean(scores),
            "min_score": min(scores),
            "std_score": statistics.stdev(scores) if len(scores) > 1 else None,
            "passes": len(runs),
            "mean_levels": statistics.mean(r["levels_completed"] for r in runs),
            "mean_actions": statistics.mean(sum(r["actions_per_level"]) for r in runs),
            "mean_tokens": statistics.mean(r.get("tokens", 0) for r in runs),
            "trial_scores": {str(r["trial"]): r["score"] for r in runs},
        }
    return {
        "mean_score": statistics.mean(v["mean_score"] for v in games.values()),
        "games": games,
        "game_count": len(games),
        "trial_count": len(records),
        "nonzero_games": sum(v["mean_score"] > 0 for v in games.values()),
        "errors": errors,
        "manifest": manifest,
    }


def compare(reference, candidate, game_ids, *, min_passes=3, min_gain=0.5, seed=20261024, samples=10000):
    """Paired game-cluster bootstrap comparison with comparability & dominance guards.

    Games are the independent sampling units. Repeats are averaged within each
    game so repeated trials never inflate statistical confidence.
    """
    reasons, deltas = [], []
    r_games, c_games = reference["games"], candidate["games"]
    for game in game_ids:
        if game not in r_games or game not in c_games:
            reasons.append(f"missing expected game {game}")
            continue
        if min(r_games[game]["passes"], c_games[game]["passes"]) < min_passes:
            reasons.append(f"too few passes for {game}")
        if set(r_games[game]["trial_scores"]) != set(c_games[game]["trial_scores"]):
            reasons.append(f"trial labels differ for {game}")
        deltas.append(c_games[game]["mean_score"] - r_games[game]["mean_score"])
    if len(game_ids) < 10:
        reasons.append("fewer than 10 games; diagnostic only")
    if reference["errors"] or candidate["errors"]:
        reasons.append("invalid or incomplete run")
    for name, data in [("reference", reference), ("candidate", candidate)]:
        if data["manifest"].get("status") != "finished":
            reasons.append(f"{name} is not a completed owned run; calibration archives cannot promote")
    for key in [
        "model",
        "hardware",
        "context_window",
        "eval_seconds_per_job",
        "split_hash",
        "profile",
        "solve_budget_seconds",
    ]:
        a, b = reference["manifest"].get(key), candidate["manifest"].get(key)
        if a is None or b is None or a != b:
            reasons.append(f"missing or unequal comparison field: {key}")
    for key in ("adoption_metric", "teacher_adapter"):
        a, b = reference["manifest"].get(key), candidate["manifest"].get(key)
        if a != b:
            reasons.append(f"incompatible measurement version: {key}")
    if not deltas:
        return {"decision": "INSUFFICIENT_EVIDENCE", "reasons": reasons}
    rng = random.Random(seed)
    draws = sorted(statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(samples))
    low = draws[int(samples * 0.025)]
    high = draws[min(samples - 1, int(samples * 0.975))]
    gain = statistics.mean(deltas)
    positive = sorted((x for x in deltas if x > 0), reverse=True)
    one_game_dominates = bool(positive and positive[0] > sum(positive) * 0.5)
    regressions = sum(x < -2.0 for x in deltas)
    if gain < min_gain:
        reasons.append(f"mean improvement below {min_gain} points")
    if low <= 0:
        reasons.append("95% game-cluster bootstrap interval includes zero")
    if one_game_dominates:
        reasons.append("more than half of positive gain comes from one game")
    if regressions > 2:
        reasons.append("more than two games regress by over two points")
    return {
        "decision": "PROMOTE" if not reasons else "HOLD",
        "mean_delta": gain,
        "bootstrap_95_ci": [low, high],
        "independent_games": len(deltas),
        "games_improved": sum(x > 0 for x in deltas),
        "games_regressed": sum(x < 0 for x in deltas),
        "reasons": reasons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--split", choices=["smoke", "development", "acceptance", "full"], default="full")
    parser.add_argument("--splits", type=Path, default=Path(__file__).resolve().parent.parent / "splits.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    games = splits[args.split]
    data = load_records(args.candidate)
    chosen = dict(data, records=[r for r in data["records"] if r["game_id"] in games])
    expected_passes = 3 if args.split == "acceptance" else data.get("manifest", {}).get("passes", 4)
    summary = summarize(chosen, games, expected_passes)
    result = {"split": args.split, "candidate": summary, "status": "ANALYZED"}
    if args.reference:
        ref = summarize(load_records(args.reference))
        result["comparison"] = compare(ref, summary, games)
    write_json(args.output, result)
    report = args.output.with_suffix(".md")
    lines = [
        "# Evaluation Summary",
        "",
        f"Split: `{args.split}` | Games: {summary['game_count']} | Trials: {summary['trial_count']}",
        f"Equal-weight mean score: **{summary['mean_score']:.6f}**",
        f"Integrity errors: {len(summary['errors'])}",
        "",
        "| Game | Mean Score | Min Score | Passes | Mean Levels |",
        "|---|---:|---:|---:|---:|",
    ]
    for game, row in summary["games"].items():
        lines.append(
            f"| {game} | {row['mean_score']:.4f} | {row['min_score']:.4f} | "
            f"{row['passes']} | {row['mean_levels']:.2f} |"
        )
    lines += ["", "Manifest: " + json.dumps(summary["manifest"], ensure_ascii=False)]
    lines += ["", "Errors: " + json.dumps(summary["errors"], ensure_ascii=False)]
    if "comparison" in result:
        lines += ["", "Comparison: " + json.dumps(result["comparison"], ensure_ascii=False)]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "mean_score": summary["mean_score"],
        "games": summary["game_count"],
        "errors": summary["errors"],
        "report": str(report),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
