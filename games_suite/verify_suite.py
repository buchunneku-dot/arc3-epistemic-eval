"""Verify ALL 10 original games x 6 levels x seeds via exact reference solvers."""
from __future__ import annotations

import argparse
import json
import random

from .registry import GAME_CLASSES


def verify(seeds: tuple[int, ...], *, check_random: bool = True, random_steps: int = 60) -> dict:
    report = {}
    all_ok = True
    for cls in GAME_CLASSES:
        ok_count = 0
        total = 0
        opt_lens = []
        random_clears = 0
        failures = []
        for seed in seeds:
            game = cls(seed=seed)
            for idx in range(cls.num_levels):
                total += 1
                sol = game.solve_level(idx, seed)
                if not sol:
                    failures.append(f"seed={seed} L{idx+1}: no solution")
                    all_ok = False
                    continue
                # Replay solution on a fresh game positioned at level idx
                g2 = cls(seed=seed)
                g2._load_level(idx)
                for act, x, y in sol:
                    g2.step(act, x, y)
                    if g2.level_idx != idx or g2.state_name == "WIN":
                        break
                if g2.level_idx > idx or g2.state_name == "WIN":
                    ok_count += 1
                    opt_lens.append(len(sol))
                else:
                    failures.append(f"seed={seed} L{idx+1}: replay did not clear (steps={len(sol)})")
                    all_ok = False
            if check_random:
                rng = random.Random(seed + 999)
                gr = cls(seed=seed)
                for _ in range(random_steps):
                    if gr.state_name == "WIN":
                        break
                    act = rng.choice(cls.available_actions)
                    if act == 6:
                        gr.step(6, rng.randrange(64), rng.randrange(64))
                    else:
                        gr.step(act)
                random_clears += len(gr.cleared)
        report[cls.game_id] = {
            "title": cls.title,
            "verified": f"{ok_count}/{total}",
            "mean_optimal_actions": round(sum(opt_lens) / len(opt_lens), 2) if opt_lens else None,
            "random_levels_cleared_per_game": round(random_clears / len(seeds), 2) if check_random else None,
            "failures": failures,
        }
    return {"all_ok": all_ok, "seeds": list(seeds), "games": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 1000, 1001])
    parser.add_argument("--no-random", action="store_true")
    args = parser.parse_args()
    res = verify(tuple(args.seeds), check_random=not args.no_random)
    print(json.dumps(res, indent=2))
    if not res["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
