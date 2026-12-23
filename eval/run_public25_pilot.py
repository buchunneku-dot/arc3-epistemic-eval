"""Bounded pilot runner for evaluating an OpenAI-compatible model on the 25 public ARC-AGI-3 games.

Uses the official offline `arc-agi` SDK and `eval/evaluate.py:game_score`.
Explicitly records budget & interface metadata so pilot runs are never confused
with full multi-hour multimodal M2 harness evaluations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .evaluate import game_score
from .runtime import write_json

HEX = "0123456789abcdef"
ACTION_MAP = {
    "UP": 1, "ACTION1": 1, "1": 1,
    "DOWN": 2, "ACTION2": 2, "2": 2,
    "LEFT": 3, "ACTION3": 3, "3": 3,
    "RIGHT": 4, "ACTION4": 4, "4": 4,
    "USE": 5, "SPACE": 5, "ACTION5": 5, "5": 5,
    "CLICK": 6, "MOUSE": 6, "ACTION6": 6, "6": 6,
    "UNDO": 7, "ACTION7": 7, "7": 7,
}
SYSTEM_PROMPT = (
    "You are playing an unfamiliar 64x64 16-color interactive grid game with no rules given. "
    "Colors are hex chars 0..f. Learn controls and goals from real frame feedback. "
    "Each turn respond with ONE JSON object only (no markdown):\n"
    '{"why":"brief reasoning","actions":[{"action":"UP"}]}\n'
    "Valid action names: UP(1), DOWN(2), LEFT(3), RIGHT(4), USE(5), CLICK(6, needs int x,y 0..63), UNDO(7). "
    "Emit 1 to 6 actions per turn (only actions listed in available_actions)."
)
JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def grid_to_text(frame) -> str:
    rows = []
    for r_idx, row in enumerate(frame):
        rows.append(f"{r_idx:02d}:" + "".join(HEX[int(v) & 15] for v in row))
    return "\n".join(rows)


def grid_diff_summary(prev, cur) -> str:
    if prev is None:
        return "initial frame"
    diffs = []
    h, w = len(cur), len(cur[0])
    for r in range(h):
        for c in range(w):
            a, b = int(prev[r][c]), int(cur[r][c])
            if a != b:
                diffs.append((r, c, a, b))
    if not diffs:
        return "0 changed cells (no-op)"
    sample = ", ".join(f"({r},{c}):{HEX[a]}->{HEX[b]}" for r, c, a, b in diffs[:16])
    more = f" (+{len(diffs)-16} more)" if len(diffs) > 16 else ""
    return f"{len(diffs)} changed cells: {sample}{more}"


def find_opencode_cli() -> str:
    env_bin = os.environ.get("OPENCODE_CLI")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ai.opencode.desktop" / "opencode-cli.exe"
    if candidate.is_file():
        return str(candidate)
    return "opencode"


def call_opencode(model: str, messages: list[dict], *, timeout: int = 180) -> tuple[str, int, int, str]:
    oc = find_opencode_cli()
    # Flatten bounded context; tell model not to invoke tools and run in an empty temp dir.
    parts = ["Do NOT call any tools, read files, or run commands. Follow instructions and reply with content only."]
    for m in messages:
        parts.append(f"### {m['role'].upper()}\n{m['content']}")
    prompt = "\n\n".join(parts)
    if len(prompt) > 26000:
        prompt = prompt[:26000]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    last_exc = None
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(prefix="oc_arc3_") as td:
                proc = subprocess.run(
                    [oc, "run", "--standalone", "--archived", "-m", model, "--format", "json", prompt],
                    cwd=td, input="", text=True, encoding="utf-8",
                    capture_output=True, timeout=timeout, creationflags=creationflags,
                )
            if proc.returncode != 0:
                raise RuntimeError(f"opencode exit {proc.returncode}: {(proc.stderr or proc.stdout)[:160]}")
            texts = []
            tok = 0
            rtok = 0
            finish = "stop"
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                t = obj.get("type")
                part = obj.get("part") or {}
                if t == "text":
                    texts.append(part.get("text") or "")
                elif t == "step_finish":
                    reason = part.get("reason") or "stop"
                    if reason == "length":
                        finish = "length"
                    tk = part.get("tokens") or {}
                    tok += int(tk.get("input", 0)) + int(tk.get("output", 0)) + int(tk.get("reasoning", 0))
                    rtok += int(tk.get("reasoning", 0))
                elif t == "error":
                    raise RuntimeError(f"opencode error: {json.dumps(obj)[:160]}")
            return "".join(texts), tok, rtok, finish
        except Exception as exc:
            last_exc = RuntimeError(f"{type(exc).__name__}: {str(exc)[:160]}")
            if attempt < 2:
                time.sleep(2 ** attempt * 2)
                continue
            raise last_exc from None
    raise last_exc


def call_llm(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    *,
    api_mode: str = "chat",
    reasoning_effort: str | None = None,
    timeout: int = 180,
):
    if api_mode == "opencode":
        return call_opencode(model, messages, timeout=timeout)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    if api_mode == "responses":
        instructions = ""
        inp = []
        for m in messages:
            if m["role"] == "system":
                instructions = m["content"]
            else:
                inp.append({"role": m["role"], "content": m["content"]})
        payload = {
            "model": model,
            "instructions": instructions,
            "input": inp,
            "max_output_tokens": max_tokens,
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        url = base_url.rstrip("/") + "/responses"
    else:
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        url = base_url.rstrip("/") + "/chat/completions"

    body = json.dumps(payload).encode("utf-8")
    last_exc = None
    for attempt in range(4):
        req = Request(url, data=body, headers=headers, method="POST")
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if api_mode == "responses":
                parts = []
                for item in data.get("output") or []:
                    if item.get("type") == "message":
                        for c in item.get("content") or []:
                            if c.get("type") == "output_text":
                                parts.append(c.get("text") or "")
                txt = "".join(parts)
                inc = (data.get("incomplete_details") or {}).get("reason") or ""
                finish = "length" if (data.get("status") == "incomplete" and inc == "max_output_tokens") else (data.get("status") or "")
                usage = data.get("usage") or {}
                tok = int(usage.get("total_tokens") or (usage.get("input_tokens", 0) + usage.get("output_tokens", 0)))
                rtok = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0))
                return txt, tok, rtok, finish
            choice = data["choices"][0]
            txt = choice["message"].get("content") or ""
            finish = choice.get("finish_reason") or ""
            usage = data.get("usage") or {}
            tok = int(usage.get("total_tokens") or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)))
            rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
            return txt, tok, rtok, finish
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:160].replace("\n", " ")
            last_exc = RuntimeError(f"HTTP {exc.code}: {detail}")
            if exc.code in (401, 402, 403, 404):
                raise last_exc from None
            if attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            raise last_exc from None
        except Exception as exc:
            last_exc = RuntimeError(f"{type(exc).__name__}: {str(exc)[:160]}")
            if attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            raise last_exc from None
    raise last_exc


def parse_actions(text: str) -> list[dict]:
    m = JSON_RE.search(text or "")
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return []
    acts = obj.get("actions")
    return acts if isinstance(acts, list) else []


def run_one_game(game_id: str, envs_dir: str, *, base_url: str, api_key: str, model: str,
                 max_decisions: int, max_actions: int, max_tokens: int,
                 api_mode: str = "chat", reasoning_effort: str | None = None) -> dict:
    from arc_agi import Arcade, OperationMode
    from arcengine import GameAction

    short = game_id.split("-")[0]
    meta_path = next(Path(envs_dir).glob(f"{short}/*/metadata.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    baselines = [int(x) for x in meta["baseline_actions"]]
    n_levels = len(baselines)

    arcade = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=envs_dir)
    env = arcade.make(short)
    frame_obj = env.reset()
    cur_grid = frame_obj.frame[-1]
    prev_grid = None
    actions_per_level = [0] * n_levels
    cur_level = 0
    total_actions = 0
    total_tokens = 0
    total_reasoning_tokens = 0
    decisions = 0
    errors = 0
    last_error = ""
    truncated = 0
    empty_parse = 0
    t0 = time.monotonic()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    while decisions < max_decisions and total_actions < max_actions:
        state_str = str(frame_obj.state)
        if "WIN" in state_str or "GAME_OVER" in state_str:
            break
        avail = list(frame_obj.available_actions)
        diff_txt = grid_diff_summary(prev_grid, cur_grid)
        user_msg = (
            f"Decision {decisions+1}/{max_decisions} | actions_used={total_actions}/{max_actions} | "
            f"level={cur_level+1}/{n_levels} | levels_completed={frame_obj.levels_completed} | "
            f"state={state_str} | available_actions={avail}\n"
            f"Diff: {diff_txt}\n"
            f"Grid:\n{grid_to_text(cur_grid)}"
        )
        # Keep system + latest 2 assistant turns + current observation to stay bounded
        if len(messages) > 5:
            messages = [messages[0]] + messages[-4:]
        messages.append({"role": "user", "content": user_msg})
        decisions += 1
        try:
            reply, tok, rtok, finish = call_llm(
                base_url, api_key, model, messages, max_tokens=max_tokens,
                api_mode=api_mode, reasoning_effort=reasoning_effort,
            )
            total_tokens += tok
            total_reasoning_tokens += rtok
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
            if total_actions >= max_actions:
                break
            if not isinstance(item, dict):
                continue
            raw_act = str(item.get("action", "")).upper().strip()
            aid = ACTION_MAP.get(raw_act)
            if aid is None or aid not in avail:
                continue
            ga = GameAction.from_id(aid)
            data = {}
            if aid == 6:
                try:
                    x = max(0, min(63, int(item.get("x", item.get("col", 0)))))
                    y = max(0, min(63, int(item.get("y", item.get("row", 0)))))
                    data = {"x": x, "y": y}
                except Exception:
                    continue
            old_completed = int(frame_obj.levels_completed)
            frame_obj = env.step(ga, data=data) if data else env.step(ga)
            if getattr(frame_obj, "frame", None):
                cur_grid = frame_obj.frame[-1]
            total_actions += 1
            if cur_level < n_levels:
                actions_per_level[cur_level] += 1
            new_completed = int(frame_obj.levels_completed)
            if new_completed > old_completed:
                cur_level = min(n_levels - 1, new_completed)
                break
            if "WIN" in str(frame_obj.state) or "GAME_OVER" in str(frame_obj.state):
                break

    completed = int(frame_obj.levels_completed)
    score = game_score(baselines, actions_per_level, completed)
    state_final = "win" if "WIN" in str(frame_obj.state) else "gave_up"
    return {
        "game_id": game_id,
        "trial": 0,
        "number_of_levels": n_levels,
        "base_actions_per_level": baselines,
        "actions_per_level": actions_per_level,
        "levels_completed": completed,
        "reported_score": score,
        "state": state_final,
        "tokens": total_tokens,
        "reasoning_tokens": total_reasoning_tokens,
        "decisions": decisions,
        "total_actions": total_actions,
        "api_errors": errors,
        "last_error": last_error,
        "truncated_turns": truncated,
        "empty_parse_turns": empty_parse,
        "wallclock_seconds": round(time.monotonic() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs-dir", required=True)
    parser.add_argument("--splits", type=Path, default=Path(__file__).resolve().parent.parent / "splits.json")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--api-mode", choices=("chat", "responses", "opencode"), default="chat")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--max-decisions", type=int, default=12)
    parser.add_argument("--max-actions", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume-from", type=Path, default=None, help="Reuse api_errors==0 records from an existing output JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    api_key = "" if args.api_mode == "opencode" else os.environ[args.api_key_env]
    games = json.loads(args.splits.read_text(encoding="utf-8"))["full"]
    records_by_id: dict[str, dict] = {}
    if args.resume_from and args.resume_from.exists():
        prev = json.loads(args.resume_from.read_text(encoding="utf-8"))
        for r in prev.get("records", []):
            if int(r.get("api_errors", 0)) == 0:
                records_by_id[r["game_id"]] = r
    todo = [gid for gid in games if gid not in records_by_id]
    print(f"Resumed {len(records_by_id)} completed games; running {len(todo)} games.", flush=True)

    def _save(status: str, elapsed: float) -> dict:
        ordered = [records_by_id[g] for g in sorted(records_by_id)]
        mean_score = sum(r["reported_score"] for r in ordered) / len(ordered) if ordered else 0.0
        total_levels = sum(r["levels_completed"] for r in ordered)
        total_tokens = sum(r["tokens"] for r in ordered)
        out = {
            "schema_version": 1,
            "manifest": {
                "status": status,
                "mode": "bounded_text_grid_pilot",
                "model": args.model,
                "api_mode": args.api_mode,
                "reasoning_effort": args.reasoning_effort or "api_default",
                "temperature": None if args.api_mode in ("responses", "opencode") else 0.0,
                "max_decisions": args.max_decisions,
                "max_actions": args.max_actions,
                "max_tokens": args.max_tokens,
                "passes": 1,
                "total_tokens": total_tokens,
                "total_levels_completed": total_levels,
                "wallclock_seconds": round(elapsed, 2),
                "validation_errors": [],
            },
            "mean_score": mean_score,
            "records": ordered,
        }
        write_json(args.output, out)
        return out

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                run_one_game, gid, args.envs_dir,
                base_url=args.base_url, api_key=api_key, model=args.model,
                max_decisions=args.max_decisions, max_actions=args.max_actions,
                max_tokens=args.max_tokens,
                api_mode=args.api_mode, reasoning_effort=args.reasoning_effort,
            ): gid
            for gid in todo
        }
        for fut in as_completed(futs):
            gid = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                print(f"{gid}: CRASHED ({type(exc).__name__}: {exc})", flush=True)
                continue
            records_by_id[rec["game_id"]] = rec
            _save("in_progress", time.monotonic() - t0)
            err_suffix = f" ({rec['last_error']})" if rec.get("last_error") else ""
            print(
                f"{rec['game_id']}: score={rec['reported_score']:.2f} "
                f"lvl={rec['levels_completed']}/{rec['number_of_levels']} "
                f"act={rec['total_actions']} trunc={rec['truncated_turns']} empty={rec['empty_parse_turns']} "
                f"tok={rec['tokens']} err={rec['api_errors']}{err_suffix} ({rec['wallclock_seconds']}s)",
                flush=True,
            )

    out = _save("finished", time.monotonic() - t0)
    err_count = sum(1 for r in out["records"] if int(r.get("api_errors", 0)) > 0)
    print(json.dumps({
        "mean_score": round(out["mean_score"], 4),
        "levels": out["manifest"]["total_levels_completed"],
        "tokens": out["manifest"]["total_tokens"],
        "errors_games": err_count,
        "seconds": out["manifest"]["wallclock_seconds"],
    }))


if __name__ == "__main__":
    main()
