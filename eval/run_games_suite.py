"""Stdlib-only evaluation runner for the 20 original 64x64 games (`games_suite/`).

Supports free local baselines (`--policy solver` and `--policy random`) as well as
LLM policies (`--policy chat|responses|opencode`) reusing the bounded text-grid
loop, exact `eval/evaluate.py:game_score`, incremental saving, resume support,
and per-game exception isolation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import tempfile
import time

from games_suite.registry import GAME_CLASSES, make_game
from .evaluate import game_score
from .run_public25_pilot import (
    ACTION_MAP,
    SYSTEM_PROMPT,
    call_llm,
    grid_diff_summary,
    grid_to_text,
    parse_actions,
)
from .runtime import write_json
from .teacher_runtime import ADOPTION_METRIC, GAME_ADAPTER, GAME_CONTRACT, adoption_rate, run_instrumented

DEFAULT_UNSEEN_GAMES = [cls.game_id for cls in GAME_CLASSES if cls.game_id >= "g11"]
ROOT = Path(__file__).resolve().parent.parent
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

PYTHON_GAME_SYSTEM = (
    "You are playing an unfamiliar 64x64 16-color interactive grid game with NO rules given. "
    "Colors are integers 0..15. Each turn emit ONE ```python ... ``` block. "
    "Your code runs in a FRESH Python process (in-memory variables do NOT persist; files in `WORK_DIR` DO persist). "
    "Pre-bound variables:\n"
    "- `GRID` (64x64 list[list[int]]), `PREV_GRID` (64x64 or None)\n"
    "- `OBS` (dict with grid, prev_grid, available_actions and level metadata); `obs` and `o` alias it\n"
    "- `AVAILABLE_ACTIONS` (list[int]: 1=UP,2=DOWN,3=LEFT,4=RIGHT,5=USE,6=CLICK(x,y),7=UNDO)\n"
    "- `LEVEL` (1-indexed), `NUM_LEVELS`, `LEVELS_COMPLETED`, `ACTIONS_USED`, `MAX_ACTIONS`\n"
    "- `WORK_DIR` (str), `EPISODE_ID` (str), `db_path` (WORK_DIR+'/state.db'), `state_path` (same)\n"
    "Print concise diagnostics to inspect objects/diffs/hypotheses. "
    "To act on the game, assign `ACTIONS = [{'action': 'UP'}, ...]` (1..8 actions; CLICK needs int x,y 0..63). "
    "Only actions in `AVAILABLE_ACTIONS` execute. Leave `ACTIONS = None` if only inspecting."
)


def build_python_system(arm: str, teachers_dir: Path) -> tuple[str, Path | None, int]:
    if arm == "raw":
        return PYTHON_GAME_SYSTEM, None, 0
    folder = teachers_dir / arm
    if not (folder / "teacher_artifact.py").is_file():
        raise FileNotFoundError(f"Missing teacher artifact: {folder}")
    # Structured-task patches require fields/callbacks that pixel games do not expose.
    # A shared game contract adapts only primitives supported by observed pixels.
    return PYTHON_GAME_SYSTEM + GAME_CONTRACT, folder, len(GAME_CONTRACT)


def run_game_python_turn(
    code: str,
    *,
    grid: list[list[int]],
    prev_grid: list[list[int]] | None,
    available_actions: list[int],
    level: int,
    num_levels: int,
    levels_completed: int,
    actions_used: int,
    max_actions: int,
    work_dir: Path,
    episode_id: str,
    teacher_dir: Path | None,
    timeout: int = 15,
) -> tuple[list | None, str, dict]:
    state_in = work_dir / "_obs_in.json"
    act_out = work_dir / "_actions_out.json"
    if act_out.exists():
        act_out.unlink()
    state_in.write_text(json.dumps({
        "grid": grid,
        "prev_grid": prev_grid,
        "available_actions": available_actions,
        "level": level,
        "num_levels": num_levels,
        "levels_completed": levels_completed,
        "actions_used": actions_used,
        "max_actions": max_actions,
    }), encoding="utf-8")

    prelude = [
        "import json, os, sys",
        f"_OBS = json.load(open({str(state_in)!r}, 'r', encoding='utf-8'))",
        "OBS = obs = o = _OBS",
        "GRID = _OBS['grid']",
        "PREV_GRID = _OBS['prev_grid']",
        "AVAILABLE_ACTIONS = _OBS['available_actions']",
        "LEVEL = _OBS['level']",
        "NUM_LEVELS = _OBS['num_levels']",
        "LEVELS_COMPLETED = _OBS['levels_completed']",
        "ACTIONS_USED = _OBS['actions_used']",
        "MAX_ACTIONS = _OBS['max_actions']",
        f"WORK_DIR = {str(work_dir)!r}",
        f"EPISODE_ID = {episode_id!r}",
        "db_path = os.path.join(WORK_DIR, 'state.db')",
        "state_path = db_path",
        "episode_id = EPISODE_ID",
        "ACTIONS = None",
    ]
    if teacher_dir is not None:
        prelude.append("teacher = GameTools(_teacher_module, db_path, EPISODE_ID)")
    epilogue = [
        "if ACTIONS is not None:",
        f"    open({str(act_out)!r}, 'w', encoding='utf-8').write(json.dumps(ACTIONS, default=str))",
    ]
    out, telemetry = run_instrumented(
        prelude, code, epilogue, work_dir=work_dir, teacher_dir=teacher_dir, timeout=timeout,
    )

    parsed = None
    if act_out.exists():
        try:
            raw = json.loads(act_out.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                parsed = raw
        except Exception:
            parsed = None
    return parsed, out, telemetry


def _optimal_baselines(game_id: str, seed: int) -> list[int]:
    g = make_game(game_id, seed=seed)
    out = []
    for idx in range(g.num_levels):
        sol = g.solve_level(idx, seed)
        out.append(max(1, len(sol)))
    return out


def _record_base(game_id: str, seed: int, n_levels: int, baselines: list[int]) -> dict:
    return {
        "game_id": game_id,
        "trial": seed,
        "number_of_levels": n_levels,
        "base_actions_per_level": baselines,
        "actions_per_level": [0] * n_levels,
        "levels_completed": 0,
        "reported_score": 0.0,
        "state": "gave_up",
        "tokens": 0,
        "reasoning_tokens": 0,
        "decisions": 0,
        "total_actions": 0,
        "api_errors": 0,
        "last_error": "",
        "truncated_turns": 0,
        "empty_parse_turns": 0,
        "wallclock_seconds": 0.0,
    }


def run_solver(game_id: str, seed: int) -> dict:
    t0 = time.monotonic()
    g = make_game(game_id, seed=seed)
    baselines = _optimal_baselines(game_id, seed)
    actions_per_level = [0] * g.num_levels
    for idx in range(g.num_levels):
        sol = g.solve_level(idx, seed)
        for act, x, y in sol:
            snap = g.step(act, x, y)
            actions_per_level[idx] += 1
            if snap["level"] - 1 > idx or snap["state"] == "WIN":
                break
    completed = len(g.cleared)
    rec = _record_base(game_id, seed, g.num_levels, baselines)
    rec.update(
        actions_per_level=actions_per_level,
        levels_completed=completed,
        reported_score=game_score(baselines, actions_per_level, completed),
        state="win" if g.state_name == "WIN" else "gave_up",
        total_actions=sum(actions_per_level),
        wallclock_seconds=round(time.monotonic() - t0, 3),
    )
    return rec


def run_random(game_id: str, seed: int, max_actions: int) -> dict:
    t0 = time.monotonic()
    g = make_game(game_id, seed=seed)
    baselines = _optimal_baselines(game_id, seed)
    actions_per_level = [0] * g.num_levels
    rng = random.Random(seed + 999)
    total = 0
    while total < max_actions and g.state_name != "WIN":
        cur_lvl = g.level_idx
        act = rng.choice(g.available_actions)
        x = rng.randrange(64) if act == 6 else None
        y = rng.randrange(64) if act == 6 else None
        g.step(act, x, y)
        actions_per_level[cur_lvl] += 1
        total += 1
    completed = len(g.cleared)
    rec = _record_base(game_id, seed, g.num_levels, baselines)
    rec.update(
        actions_per_level=actions_per_level,
        levels_completed=completed,
        reported_score=game_score(baselines, actions_per_level, completed),
        state="win" if g.state_name == "WIN" else "gave_up",
        total_actions=total,
        wallclock_seconds=round(time.monotonic() - t0, 3),
    )
    return rec


def run_python_llm_game(
    game_id: str,
    seed: int,
    *,
    arm: str,
    teachers_dir: Path,
    api_mode: str,
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str | None,
    max_decisions: int,
    max_actions: int,
    max_tokens: int,
) -> dict:
    t0 = time.monotonic()
    system_prompt, teacher_dir, prompt_delta = build_python_system(arm, teachers_dir)
    g = make_game(game_id, seed=seed)
    baselines = _optimal_baselines(game_id, seed)
    n_levels = g.num_levels
    cur_grid = g.render()
    prev_grid = None
    actions_per_level = [0] * n_levels
    avail = list(g.available_actions)
    ep_id = f"{arm}_{game_id}_{seed}"

    total_actions = 0
    total_tokens = 0
    total_rtok = 0
    decisions = 0
    code_calls = 0
    adopted_calls = 0
    attempted_calls = 0
    runtime_errors = 0
    python_timeouts = 0
    turn_metrics = []
    errors = 0
    last_error = ""
    truncated = 0
    empty_parse = 0
    last_stdout = "Initial frame ready. Inspect `GRID` and emit `ACTIONS` to probe controls."

    with tempfile.TemporaryDirectory(prefix=f"gs_{ep_id}_") as tmp:
        work_dir = Path(tmp)
        messages = [{"role": "system", "content": system_prompt}]
        while decisions < max_decisions and total_actions < max_actions and g.state_name != "WIN":
            cur_level = g.level_idx
            diff_txt = grid_diff_summary(prev_grid, cur_grid)
            user_msg = (
                f"Turn {decisions+1}/{max_decisions} | actions_used={total_actions}/{max_actions} | "
                f"level={cur_level+1}/{n_levels} | cleared={len(g.cleared)} | "
                f"state={g.state_name} | available_actions={avail}\n"
                f"Last diff: {diff_txt}\n"
                f"Last Python output:\n{last_stdout}"
            )
            if len(messages) > 7:
                messages = [messages[0]] + messages[-6:]
            messages.append({"role": "user", "content": user_msg})
            decisions += 1
            try:
                reply, tok, rtok, finish = call_llm(
                    base_url, api_key, model, messages,
                    max_tokens=max_tokens, api_mode=api_mode,
                    reasoning_effort=reasoning_effort,
                )
                total_tokens += tok
                total_rtok += rtok
                if finish == "length":
                    truncated += 1
            except Exception as exc:
                errors += 1
                last_error = str(exc)[:200]
                messages.append({"role": "assistant", "content": f"ERROR: {type(exc).__name__}"})
                if "HTTP 401" in last_error or "HTTP 402" in last_error or errors >= 2:
                    break
                continue
            messages.append({"role": "assistant", "content": reply[:1500]})
            blocks = CODE_BLOCK_RE.findall(reply or "")
            if not blocks:
                empty_parse += 1
                last_stdout = "No ```python``` block found. Emit one ```python``` block."
                continue
            code = blocks[-1].strip()
            code_calls += 1
            acts, stdout, telemetry = run_game_python_turn(
                code,
                grid=cur_grid, prev_grid=prev_grid,
                available_actions=avail, level=cur_level + 1,
                num_levels=n_levels, levels_completed=len(g.cleared),
                actions_used=total_actions, max_actions=max_actions,
                work_dir=work_dir, episode_id=ep_id, teacher_dir=teacher_dir,
            )
            adopted_calls += int(telemetry["adopted"])
            attempted_calls += int(telemetry["teacher_calls_started"] > 0)
            runtime_errors += int(telemetry["runtime_error"])
            python_timeouts += int(telemetry["timed_out"])
            turn_metrics.append({"turn": decisions, "actions_executed": 0, **telemetry})
            last_stdout = stdout or "(no output)"
            if not acts:
                continue
            prev_grid = cur_grid
            stepped = 0
            for item in acts[:8]:
                if total_actions >= max_actions or g.state_name == "WIN":
                    break
                if isinstance(item, int):
                    aid, x, y = item, None, None
                elif isinstance(item, dict):
                    aid = ACTION_MAP.get(str(item.get("action", "")).upper().strip())
                    x = y = None
                    if aid == 6:
                        try:
                            x = max(0, min(63, int(item.get("x", item.get("col", 0)))))
                            y = max(0, min(63, int(item.get("y", item.get("row", 0)))))
                        except Exception:
                            continue
                else:
                    continue
                if aid is None or aid not in avail:
                    continue
                old_lvl = g.level_idx
                old_cleared = len(g.cleared)
                snap = g.step(aid, x, y)
                cur_grid = snap["frame"]
                actions_per_level[old_lvl] += 1
                total_actions += 1
                stepped += 1
                turn_metrics[-1]["actions_executed"] = stepped
                if len(g.cleared) > old_cleared or snap["state"] == "WIN":
                    last_stdout += f"\n[LEVEL CLEARED -> {len(g.cleared)}/{n_levels}]"
                    break
            if stepped == 0:
                last_stdout += "\n[0 valid actions executed]"

    completed = len(g.cleared)
    rec = _record_base(game_id, seed, n_levels, baselines)
    rec.update(
        arm=arm,
        prompt_delta_chars=prompt_delta,
        code_calls=code_calls,
        adopted_calls=adopted_calls,
        adoption_metric=ADOPTION_METRIC,
        teacher_adapter=GAME_ADAPTER,
        adoption_rate=adoption_rate(adopted_calls, code_calls),
        attempted_calls=attempted_calls,
        runtime_errors=runtime_errors,
        python_timeouts=python_timeouts,
        turn_metrics=turn_metrics,
        actions_per_level=actions_per_level,
        levels_completed=completed,
        reported_score=game_score(baselines, actions_per_level, completed),
        state="win" if g.state_name == "WIN" else "gave_up",
        tokens=total_tokens,
        reasoning_tokens=total_rtok,
        decisions=decisions,
        total_actions=total_actions,
        api_errors=errors,
        last_error=last_error,
        truncated_turns=truncated,
        empty_parse_turns=empty_parse,
        wallclock_seconds=round(time.monotonic() - t0, 2),
    )
    return rec


def run_llm_game(
    game_id: str,
    seed: int,
    *,
    api_mode: str,
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str | None,
    max_decisions: int,
    max_actions: int,
    max_tokens: int,
) -> dict:
    t0 = time.monotonic()
    g = make_game(game_id, seed=seed)
    baselines = _optimal_baselines(game_id, seed)
    n_levels = g.num_levels
    cur_grid = g.render()
    prev_grid = None
    actions_per_level = [0] * n_levels
    avail = list(g.available_actions)

    total_actions = 0
    total_tokens = 0
    total_rtok = 0
    decisions = 0
    errors = 0
    last_error = ""
    truncated = 0
    empty_parse = 0

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    while decisions < max_decisions and total_actions < max_actions and g.state_name != "WIN":
        cur_level = g.level_idx
        diff_txt = grid_diff_summary(prev_grid, cur_grid)
        user_msg = (
            f"Decision {decisions+1}/{max_decisions} | actions_used={total_actions}/{max_actions} | "
            f"level={cur_level+1}/{n_levels} | levels_completed={len(g.cleared)} | "
            f"state={g.state_name} | available_actions={avail}\n"
            f"Diff: {diff_txt}\n"
            f"Grid:\n{grid_to_text(cur_grid)}"
        )
        if len(messages) > 5:
            messages = [messages[0]] + messages[-4:]
        messages.append({"role": "user", "content": user_msg})
        decisions += 1
        try:
            reply, tok, rtok, finish = call_llm(
                base_url, api_key, model, messages,
                max_tokens=max_tokens, api_mode=api_mode,
                reasoning_effort=reasoning_effort,
            )
            total_tokens += tok
            total_rtok += rtok
            if finish == "length":
                truncated += 1
        except Exception as exc:
            errors += 1
            last_error = str(exc)[:200]
            messages.append({"role": "assistant", "content": f"ERROR: {type(exc).__name__}"})
            if "HTTP 401" in last_error or "HTTP 402" in last_error or errors >= 2:
                break
            continue
        messages.append({"role": "assistant", "content": reply[:600]})

        acts = parse_actions(reply)[:6]
        if not acts:
            empty_parse += 1
            continue
        prev_grid = cur_grid
        for item in acts:
            if total_actions >= max_actions or g.state_name == "WIN":
                break
            if not isinstance(item, dict):
                continue
            aid = ACTION_MAP.get(str(item.get("action", "")).upper().strip())
            if aid is None or aid not in avail:
                continue
            x = y = None
            if aid == 6:
                try:
                    x = max(0, min(63, int(item.get("x", item.get("col", 0)))))
                    y = max(0, min(63, int(item.get("y", item.get("row", 0)))))
                except Exception:
                    continue
            old_lvl = g.level_idx
            old_cleared = len(g.cleared)
            snap = g.step(aid, x, y)
            cur_grid = snap["frame"]
            actions_per_level[old_lvl] += 1
            total_actions += 1
            if len(g.cleared) > old_cleared or snap["state"] == "WIN":
                break

    completed = len(g.cleared)
    rec = _record_base(game_id, seed, n_levels, baselines)
    rec.update(
        actions_per_level=actions_per_level,
        levels_completed=completed,
        reported_score=game_score(baselines, actions_per_level, completed),
        state="win" if g.state_name == "WIN" else "gave_up",
        tokens=total_tokens,
        reasoning_tokens=total_rtok,
        decisions=decisions,
        total_actions=total_actions,
        api_errors=errors,
        last_error=last_error,
        truncated_turns=truncated,
        empty_parse_turns=empty_parse,
        wallclock_seconds=round(time.monotonic() - t0, 2),
    )
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("solver", "random", "chat", "responses", "opencode"), required=True)
    parser.add_argument("--games", nargs="+", default=DEFAULT_UNSEEN_GAMES)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default="")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--mode", choices=("text", "python"), default="text")
    parser.add_argument("--arm", default="raw")
    parser.add_argument("--teachers-dir", type=Path, default=ROOT / "teachers")
    parser.add_argument("--max-decisions", type=int, default=20)
    parser.add_argument("--max-actions", type=int, default=96)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    is_llm = args.policy in ("chat", "responses", "opencode")
    if is_llm and not args.model:
        parser.error("--model is required for LLM policies")
    python_policy = is_llm and args.mode == "python"
    if not python_policy and args.arm != "raw":
        parser.error("teacher arms require an LLM policy and --mode python")
    api_key = os.environ[args.api_key_env] if args.policy in ("chat", "responses") else ""

    records_by_id: dict[str, dict] = {}
    settings = {
        "policy": args.policy, "mode": args.mode, "arm": args.arm,
        "model": args.model or args.policy, "seed": args.seed,
        "max_decisions": args.max_decisions, "max_actions": args.max_actions,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort or ("api_default" if is_llm else "none"),
    }
    if python_policy:
        settings.update(adoption_metric=ADOPTION_METRIC, teacher_adapter=GAME_ADAPTER)
    if args.resume_from:
        prev = json.loads(args.resume_from.read_text(encoding="utf-8"))
        manifest = prev.get("manifest", {})
        if any(manifest.get(k) != v for k, v in settings.items()):
            parser.error("resume manifest differs from this run (including telemetry/adapter version)")
        for r in prev.get("records", []):
            if r["game_id"] in args.games and int(r.get("api_errors", 0)) == 0:
                records_by_id[r["game_id"]] = r
    todo = [gid for gid in args.games if gid not in records_by_id]
    print(f"Resumed {len(records_by_id)} completed games; running {len(todo)} games (policy={args.policy}, seed={args.seed}).", flush=True)

    def _save(status: str, elapsed: float) -> dict:
        ordered = [records_by_id[g] for g in sorted(records_by_id)]
        mean_score = sum(r["reported_score"] for r in ordered) / len(ordered) if ordered else 0.0
        out = {
            "schema_version": 1,
            "suite": "games_suite",
            "manifest": {
                "status": status,
                **settings,
                "games": args.games,
                "total_tokens": sum(r["tokens"] for r in ordered),
                "total_reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in ordered),
                "total_levels_completed": sum(r["levels_completed"] for r in ordered),
                "wallclock_seconds": round(elapsed, 2),
                "validation_errors": [],
            },
            "mean_score": mean_score,
            "records": ordered,
        }
        if python_policy:
            calls = sum(r["code_calls"] for r in ordered)
            used = sum(r["adopted_calls"] for r in ordered)
            out["manifest"].update(code_calls=calls, adopted_calls=used,
                                   adoption_rate=adoption_rate(used, calls))
        if status == "finished":
            missing = sorted(set(args.games) - records_by_id.keys())
            if missing:
                out["manifest"].update(status="incomplete", validation_errors=[f"Missing games: {missing}"])
        write_json(args.output, out)
        return out

    def _run(gid: str) -> dict:
        if args.policy == "solver":
            return run_solver(gid, args.seed)
        if args.policy == "random":
            return run_random(gid, args.seed, args.max_actions)
        if args.mode == "python":
            return run_python_llm_game(
                gid, args.seed,
                arm=args.arm, teachers_dir=args.teachers_dir,
                api_mode=args.policy, base_url=args.base_url, api_key=api_key,
                model=args.model, reasoning_effort=args.reasoning_effort,
                max_decisions=args.max_decisions, max_actions=args.max_actions,
                max_tokens=args.max_tokens,
            )
        return run_llm_game(
            gid, args.seed,
            api_mode=args.policy, base_url=args.base_url, api_key=api_key,
            model=args.model, reasoning_effort=args.reasoning_effort,
            max_decisions=args.max_decisions, max_actions=args.max_actions,
            max_tokens=args.max_tokens,
        )

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_run, gid): gid for gid in todo}
        for fut in as_completed(futs):
            gid = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                print(f"{gid}: CRASHED ({type(exc).__name__}: {exc})", flush=True)
                continue
            records_by_id[gid] = rec
            _save("in_progress", time.monotonic() - t0)
            print(
                f"{gid}: score={rec['reported_score']:.2f} lvl={rec['levels_completed']}/{rec['number_of_levels']} "
                f"act={rec['total_actions']} trunc={rec['truncated_turns']}/{rec['decisions']} "
                f"tok={rec['tokens']} rtok={rec['reasoning_tokens']} err={rec['api_errors']} ({rec['wallclock_seconds']}s)",
                flush=True,
            )

    out = _save("finished", time.monotonic() - t0)
    if out["manifest"]["status"] != "finished":
        raise SystemExit(out["manifest"]["validation_errors"][0])
    print(json.dumps({
        "mean_score": round(out["mean_score"], 4),
        "levels": out["manifest"]["total_levels_completed"],
        "tokens": out["manifest"]["total_tokens"],
        "reasoning_tokens": out["manifest"]["total_reasoning_tokens"],
        "seconds": out["manifest"]["wallclock_seconds"],
    }))


if __name__ == "__main__":
    main()
