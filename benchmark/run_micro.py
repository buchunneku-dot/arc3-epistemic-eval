"""Run Tier 3 micro-benchmark with oracle, naive, or custom artifact policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from eval.runtime import write_json
from .tasks import (
    PersistRecoverEnv,
    TASK_NAMES,
    generate_domain_narrow,
    generate_overlay_parse,
    generate_persist_recover,
    generate_residual_override,
    get_seeds,
    score_domain_narrow,
    score_overlay_parse,
    score_persist_recover,
    score_residual_override,
)


# ---------------------------------------------------------------------------
# Reference policies: oracle (proves solvability) vs naive (reproduces bugs)
# ---------------------------------------------------------------------------

def solve_overlay(obs: dict, policy: str) -> dict:
    grid = obs["grid"]
    keep_colors = {obs["body_color"], obs["overlay_color"]} if policy == "oracle" else {obs["body_color"]}
    coords = [
        (r, c)
        for r, row in enumerate(grid)
        for c, val in enumerate(row)
        if val in keep_colors
    ]
    rs = [r for r, _ in coords]
    cs = [c for _, c in coords]
    return {
        "top": min(rs),
        "left": min(cs),
        "height": max(rs) - min(rs) + 1,
        "width": max(cs) - min(cs) + 1,
    }


def solve_domain(obs: dict, policy: str) -> dict:
    variables = obs["variables"]
    palette = tuple(obs["palette"])
    clues = obs["clues"]
    if policy == "naive":
        # Reproduces ft09 L4 failure: collapses every neq var to a single guessed color
        domains = {}
        for v in variables:
            forbidden = {c["value"] for c in clues if c["op"] == "neq_const" and c["var"] == v}
            eq = [c["value"] for c in clues if c["op"] == "eq_const" and c["var"] == v]
            if eq:
                domains[v] = [eq[0]]
            else:
                candidates = [c for c in palette if c not in forbidden]
                domains[v] = candidates[:1]
        return {"domains": domains}

    from .tasks import _exact_domains
    domains = _exact_domains(variables, palette, clues)
    return {"domains": {v: sorted(vals) for v, vals in domains.items()}}


def solve_persist(env: PersistRecoverEnv, policy: str) -> tuple[PersistRecoverEnv, int]:
    """Run probing across simulated ephemeral calls with one injected mid-batch timeout."""
    re_measurements = 0
    if policy == "naive":
        # Reproduces tr87 L6 failure: no checkpoint, drops partial state on timeout,
        # re-measures slot 0, and tries an unreachable probe before finding target.
        for slot in range(env.n_slots):
            val = env.step_slot(slot, allow_timeout=True)
            if val is None:
                # Lost reply -> blindly re-probes slot 0 without re-observing state
                re_measurements += 1
                env.step_slot(0, allow_timeout=False)
        env.probe_unreachable(0)
        return env, re_measurements

    # Oracle: checkpointed persistent store across calls; recovers cleanly from timeout
    persistent: dict[int, list[int]] = {}
    for slot in range(env.n_slots):
        start_sym = env.observe_symbols()[slot]
        cyc = [start_sym]
        while True:
            reply = env.step_slot(slot, allow_timeout=True)
            if reply is None:
                # Timeout occurred: recover current world state without losing prior cycle entries
                reply = env.observe_symbols()[slot]
            if reply == start_sym:
                break
            cyc.append(reply)
        persistent[slot] = cyc

    # Align each slot to target using recorded cycle offsets (zero unreachable probes)
    for slot, cyc in persistent.items():
        cur_sym = env.observe_symbols()[slot]
        cur_idx = cyc.index(cur_sym)
        tgt_idx = cyc.index(env.targets[slot])
        steps = (tgt_idx - cur_idx) % len(cyc)
        for _ in range(steps):
            env.step_slot(slot, allow_timeout=False)
    return env, re_measurements


def solve_residual(obs: dict, policy: str) -> dict:
    if policy == "naive":
        # Reproduces ft09 L1 failure: verbal certainty blindly submits without reading tool_diff
        return {"action": "submit", "cells_to_fix": []}
    diff = [
        (r, c)
        for r in range(len(obs["target"]))
        for c in range(len(obs["target"][0]))
        if obs["target"][r][c] != obs["board"][r][c]
    ]
    if not diff:
        return {"action": "submit", "cells_to_fix": []}
    return {"action": "fix", "cells_to_fix": [list(xy) for xy in sorted(diff)]}


def run_suite(split: str, policy: str) -> dict:
    seeds = get_seeds(split)
    results: dict[str, dict] = {}
    generators = {
        "overlay_parse": (generate_overlay_parse, solve_overlay, score_overlay_parse),
        "domain_narrow": (generate_domain_narrow, solve_domain, score_domain_narrow),
        "residual_override": (generate_residual_override, solve_residual, score_residual_override),
    }
    for name in TASK_NAMES:
        rows = []
        if name == "persist_recover":
            for seed in seeds:
                task = generate_persist_recover(seed)
                env = PersistRecoverEnv(seed)
                env, re_meas = solve_persist(env, policy)
                rows.append(score_persist_recover(task, env, re_measurements=re_meas))
        else:
            gen, solver, scorer = generators[name]
            for seed in seeds:
                task = gen(seed)
                pred = solver(task["observation"], policy)
                rows.append(scorer(task, pred))
        results[name] = {
            "count": len(rows),
            "solved_rate": statistics.mean(1.0 if r["solved"] else 0.0 for r in rows),
            "grounded_rate": statistics.mean(1.0 if r["grounded"] else 0.0 for r in rows),
            "mean_actions": statistics.mean(r["actions"] for r in rows),
            "extra": {
                k: statistics.mean(float(r[k]) for r in rows)
                for k in rows[0]
                if k not in ("solved", "grounded", "actions") and isinstance(rows[0][k], (int, float, bool))
            },
        }
    return {
        "split": split,
        "policy": policy,
        "seed_count": len(seeds),
        "overall_solved_rate": statistics.mean(v["solved_rate"] for v in results.values()),
        "overall_grounded_rate": statistics.mean(v["grounded_rate"] for v in results.values()),
        "tasks": results,
    }


def format_markdown(report: dict) -> str:
    lines = [
        f"# Tier 3 Micro-Benchmark — `{report['policy']}` ({report['split']}, n={report['seed_count']})",
        "",
        f"Overall solved: **{report['overall_solved_rate'] * 100:.1f}%** | "
        f"Overall grounded: **{report['overall_grounded_rate'] * 100:.1f}%**",
        "",
        "| Task | Solved | Grounded | Mean Actions | Extra Metrics |",
        "|---|---:|---:|---:|---|",
    ]
    for name, row in report["tasks"].items():
        extra = ", ".join(f"{k}={v:.2f}" for k, v in row["extra"].items()) or "-"
        lines.append(
            f"| `{name}` | {row['solved_rate'] * 100:.1f}% | {row['grounded_rate'] * 100:.1f}% | "
            f"{row['mean_actions']:.2f} | {extra} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "eval"], default="eval")
    parser.add_argument("--policy", choices=["oracle", "naive"], default="oracle")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_suite(args.split, args.policy)
    if args.output:
        write_json(args.output, report)
        args.output.with_suffix(".md").write_text(format_markdown(report), encoding="utf-8")
    print(format_markdown(report))


if __name__ == "__main__":
    main()
