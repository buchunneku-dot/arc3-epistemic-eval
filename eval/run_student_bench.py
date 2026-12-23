"""Unified student benchmark runner (stdlib-only) for SGLang / OpenAI-compatible endpoints.

Evaluates `raw` vs isolated teacher artifacts (`teachers/<id>/`) on Tier 3
controlled micro-tasks (`benchmark/tasks.py`, sealed eval seeds). For the original
64x64 multi-level games (`games_suite/`, e.g. unseen `g11`–`g20`), use
`eval/run_games_suite.py`.

Exports `schema_version: 1` diagnostic JSON with execution-based adoption and
task-specific grounded/solved checks. Micro-task records are not full-game
score vectors and are not inputs to the game promotion gate.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from benchmark.tasks import (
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
from .runtime import write_json
from .teacher_runtime import ADOPTION_METRIC, adoption_rate, run_instrumented

ROOT = Path(__file__).resolve().parent.parent
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

BASE_MICRO_SYSTEM = (
    "You solve structured reasoning tasks using Python. "
    "Each turn, emit ONE ```python ... ``` code block that assigns a JSON-serializable dict "
    "to the variable `RESULT` (or `ANSWER`). Each Python call runs in a FRESH process: "
    "in-memory variables do NOT persist across calls, while files in `WORK_DIR` DO persist. "
    "Pre-bound variables in every call: `OBS` (dict), `WORK_DIR` (str), `EPISODE_ID` (str). "
    "For `persist_recover`, `STEP_SLOT(slot_idx)` advances a slot and returns the new symbol "
    "(or None on an injected timeout while state STILL advances), `OBSERVE()` returns current symbols, "
    "and `PROBE_UNREACHABLE(slot_idx)` logs a wasted unreachable probe."
)


def chat_completion_responses(base_url: str, api_key: str, model: str, messages: list[dict], *,
                              max_tokens: int = 1024, temperature: float = 0.0,
                              reasoning_effort: str | None = None, timeout: int = 180) -> tuple[str, int]:
    """Call OpenAI /v1/responses endpoint (supports native reasoning.effort='max')."""
    instructions = ""
    inp = []
    for m in messages:
        if m.get("role") == "system":
            instructions = m.get("content", "")
        else:
            inp.append({"role": m.get("role", "user"), "content": m.get("content", "")})
    payload: dict = {
        "model": model,
        "instructions": instructions,
        "input": inp,
        "max_output_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    url = base_url.rstrip("/") + "/responses"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(payload).encode("utf-8")
    last_exc = None
    for attempt in range(4):
        req = Request(url, data=body, headers=headers, method="POST")
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = []
            for item in data.get("output") or []:
                if item.get("type") == "message":
                    for c in item.get("content") or []:
                        if c.get("type") == "output_text":
                            parts.append(c.get("text") or "")
            usage = data.get("usage") or {}
            tokens = int(usage.get("total_tokens") or (usage.get("input_tokens", 0) + usage.get("output_tokens", 0)))
            return "".join(parts), tokens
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


def chat_completion(base_url: str, api_key: str, model: str, messages: list[dict], *,
                    max_tokens: int = 1024, temperature: float = 0.0, timeout: int = 120) -> tuple[str, int]:
    """Call an OpenAI-compatible /chat/completions endpoint and return (text, total_tokens)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]["message"]
    text = choice.get("content") or ""
    usage = data.get("usage") or {}
    tokens = int(usage.get("total_tokens") or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)))
    return text, tokens


def chat_completion_opencode(base_url: str, api_key: str, model: str, messages: list[dict], *,
                             max_tokens: int = 1024, temperature: float = 0.0, timeout: int = 180) -> tuple[str, int]:
    """Call local `opencode-cli.exe run --standalone --archived --format json` (no tools)."""
    oc = os.environ.get("OPENCODE_CLI") or str(
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ai.opencode.desktop" / "opencode-cli.exe"
    )
    if not Path(oc).is_file():
        oc = "opencode"
    parts = ["Do NOT call any tools, read files, or run commands. Reply directly with the requested output."]
    for m in messages:
        parts.append(f"### {m.get('role', 'user').upper()}\n{m.get('content', '')}")
    prompt = "\n\n".join(parts)[:26000]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    last_exc = None
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(prefix="oc_t3_") as td:
                proc = subprocess.run(
                    [oc, "run", "--standalone", "--archived", "-m", model, "--format", "json", prompt],
                    cwd=td, input="", text=True, encoding="utf-8",
                    capture_output=True, timeout=timeout, creationflags=creationflags,
                )
            if proc.returncode != 0:
                raise RuntimeError(f"opencode exit {proc.returncode}: {(proc.stderr or proc.stdout)[:200]}")
            texts = []
            tokens = 0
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
                    tk = part.get("tokens") or {}
                    tokens += int(tk.get("input", 0)) + int(tk.get("output", 0)) + int(tk.get("reasoning", 0))
                elif t == "error":
                    raise RuntimeError(f"opencode error: {json.dumps(obj)[:200]}")
            return "".join(texts), tokens
        except Exception as exc:
            last_exc = RuntimeError(f"{type(exc).__name__}: {str(exc)[:160]}")
            if attempt < 2:
                time.sleep(2 ** attempt * 2)
                continue
            raise last_exc from None
    raise last_exc


def chat_completion_qoder(base_url: str, api_key: str, model: str, messages: list[dict], *,
                          max_tokens: int = 1024, temperature: float = 0.0, timeout: int = 120) -> tuple[str, int]:
    """Call local `qodercli.exe` non-interactively (no tools, no session persistence)."""
    qoder = Path.home() / ".qoder" / "bin" / "qodercli" / "qodercli.exe"
    if not qoder.is_file():
        raise FileNotFoundError(f"qodercli.exe not found at {qoder}")
    parts = []
    for m in messages:
        role = m.get("role", "user").upper()
        parts.append(f"### {role}\n{m.get('content', '')}")
    prompt = "\n\n".join(parts)
    args = [
        str(qoder),
        "-p",
        "--model",
        model or "Qwen3.8-Flash",
        "--no-session-persistence",
        "--tools",
        "",
        "--strict-mcp-config",
        "--max-output-tokens",
        str(max(128, max_tokens)),
        "--max-model-request-retries",
        "0",
        "--output-format",
        "json",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        args,
        input=prompt,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=timeout,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"qodercli exited {proc.returncode}: {(proc.stderr or proc.stdout)[:300]}")
    data = json.loads(proc.stdout)
    if data.get("is_error") or data.get("subtype") != "success":
        raise RuntimeError(f"qodercli error: {str(data)[:300]}")
    text = data.get("result") or ""
    usage = data.get("usage") or {}
    tokens = int(usage.get("total_tokens") or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)))
    return text, tokens


def extract_python(text: str) -> str | None:
    blocks = CODE_BLOCK_RE.findall(text or "")
    if blocks:
        return blocks[-1].strip()
    return None


def build_system_prompt(arm: str, teachers_dir: Path) -> tuple[str, Path | None, int]:
    if arm == "raw":
        return BASE_MICRO_SYSTEM, None, 0
    folder = teachers_dir / arm
    patch_path = folder / "student_adapter_patch.md"
    patch = patch_path.read_text(encoding="utf-8").strip()
    addon = "\n\n## Grounding Helper Contract\n" + patch
    return BASE_MICRO_SYSTEM + addon, folder, len(addon)


def run_python_ephemeral(code: str, *, obs: dict, work_dir: Path, episode_id: str,
                         teacher_dir: Path | None, timeout: int = 20,
                         persist_state: dict | None = None) -> tuple[dict | None, str, dict]:
    """Run one student Python snippet in a brand-new subprocess (fresh heap every call)."""
    env_file = work_dir / "_env_state.json"
    if persist_state is not None:
        env_file.write_text(json.dumps(persist_state), encoding="utf-8")
    result_file = work_dir / "_result.json"
    if result_file.exists():
        result_file.unlink()

    prelude_lines = [
        "import json, os, sys",
        f"WORK_DIR = {str(work_dir)!r}",
        f"EPISODE_ID = {episode_id!r}",
        f"OBS = json.loads({json.dumps(obs)!r})",
        "db_path = os.path.join(WORK_DIR, 'state.db')",
        "state_path = db_path",
        "episode_id = EPISODE_ID",
        "obs = OBS",
        "o = OBS",
        "RESULT = None",
        "ANSWER = None",
    ]
    if persist_state is not None:
        prelude_lines += [
            f"_ENV_FILE = {str(env_file)!r}",
            "def _load_env(): return json.load(open(_ENV_FILE, 'r', encoding='utf-8'))",
            "def _save_env(d): open(_ENV_FILE, 'w', encoding='utf-8').write(json.dumps(d))",
            "def OBSERVE():",
            "    d = _load_env()",
            "    return [d['cycles'][i][d['pos'][i]] for i in range(d['n_slots'])]",
            "def STEP_SLOT(slot, _action_id=None):",
            "    d = _load_env()",
            "    d['probes'] += 1; d['real_actions'] += 1",
            "    d['pos'][slot] = (d['pos'][slot] + 1) % len(d['cycles'][slot])",
            "    timed = (not d['timeout_fired']) and (d['probes'] >= d['timeout_at_probe'])",
            "    if timed: d['timeout_fired'] = True; d['lost_actions'] += 1",
            "    if _action_id is not None: d.setdefault('receipts', {})[_action_id] = 'applied'",
            "    _save_env(d)",
            "    if timed: return None",
            "    return d['cycles'][slot][d['pos'][slot]]",
            "def PROBE_UNREACHABLE(slot):",
            "    d = _load_env()",
            "    d['real_actions'] += 1; d['unreachable_probes'] += 1",
            "    _save_env(d)",
            "    return -1",
            "class _EnvProxy:",
            "    observe_symbols = staticmethod(OBSERVE)",
            "    @staticmethod",
            "    def step_slot(i, allow_timeout=True): return STEP_SLOT(i)",
            "env = _EnvProxy()",
            "read_symbols = OBSERVE",
            "step_one = STEP_SLOT",
            "def _execute_slot(slot, action_id, timeout_seconds):",
            "    reply = STEP_SLOT(slot, action_id)",
            "    return None if reply is None else OBSERVE()",
            "def _settle_slot(action_id): return _load_env().get('receipts', {}).get(action_id)",
        ]

    if "board" in obs and "target" in obs:
        prelude_lines += [
            "def read_fresh_obs(snapshot=json.dumps(OBS)): return json.loads(snapshot)",
            "def submit(): return {'action': 'submit', 'cells_to_fix': []}",
        ]
    if teacher_dir is not None:
        prelude_lines += ["if hasattr(_teacher_module, 'Grounding'):"]
        if persist_state is not None:
            prelude_lines += [
                "    g = _teacher_module.Grounding(db_path, episode_id, observe=OBSERVE,",
                "        execute=_execute_slot, settle=_settle_slot)",
            ]
        elif "board" in obs and "target" in obs:
            prelude_lines += [
                "    g = _teacher_module.Grounding(db_path, episode_id, observe=read_fresh_obs, submit=submit)",
            ]
        else:
            prelude_lines.append("    g = _teacher_module.Grounding(db_path, episode_id)")

    epilogue_lines = [
        "_out = RESULT if RESULT is not None else ANSWER",
        "if _out is not None:",
        f"    open({str(result_file)!r}, 'w', encoding='utf-8').write(json.dumps(_out, default=str))",
    ]
    output, telemetry = run_instrumented(
        prelude_lines, code, epilogue_lines,
        work_dir=work_dir, teacher_dir=teacher_dir, timeout=timeout,
    )

    if persist_state is not None and env_file.exists():
        persist_state.update(json.loads(env_file.read_text(encoding="utf-8")))

    parsed = None
    if result_file.exists():
        try:
            parsed = json.loads(result_file.read_text(encoding="utf-8"))
        except Exception:
            parsed = None
    return parsed, output, telemetry


TASK_SCHEMAS = {
    "overlay_parse": "RESULT = {'top': int, 'left': int, 'height': int, 'width': int} (bounding box covering body_color and overlay_color, excluding decoy_color).",
    "domain_narrow": "RESULT = {'domains': {var_name: [sorted allowed ints], ...}} for every variable in OBS['variables'].",
    "persist_recover": "Drive STEP_SLOT(slot_idx) until OBSERVE() == OBS['targets']; RESULT = {'symbols': OBSERVE()}.",
    "residual_override": "RESULT = {'action': 'submit', 'cells_to_fix': []} if board matches target, else {'action': 'fix', 'cells_to_fix': [[r, c], ...]}.",
}


def eval_micro_arm(arm: str, *, base_url: str, api_key: str, model: str,
                   split: str, seed_limit: int, max_turns: int,
                   teachers_dir: Path, max_tokens: int = 1024,
                   chat_fn=chat_completion, reasoning_effort: str | None = None) -> dict:
    system_prompt, teacher_dir, prompt_delta = build_system_prompt(arm, teachers_dir)
    seeds = list(get_seeds(split))[:seed_limit]
    gens = {
        "overlay_parse": (generate_overlay_parse, score_overlay_parse),
        "domain_narrow": (generate_domain_narrow, score_domain_narrow),
        "persist_recover": (generate_persist_recover, None),
        "residual_override": (generate_residual_override, score_residual_override),
    }

    records = []
    total_tokens = 0
    total_calls = 0
    adopted_calls = 0
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f"arc3_{arm}_") as tmp:
        for task_name in TASK_NAMES:
            gen, scorer = gens[task_name]
            for seed in seeds:
                task = gen(seed)
                obs = task["observation"]
                ep_id = f"{arm}_{task_name}_{seed}"
                work_dir = Path(tmp) / ep_id
                work_dir.mkdir(parents=True, exist_ok=True)
                p_env = PersistRecoverEnv(seed) if task_name == "persist_recover" else None
                p_state = (
                    {
                        "n_slots": p_env.n_slots,
                        "cycles": [list(c) for c in p_env.cycles],
                        "pos": list(p_env.pos),
                        "targets": list(p_env.targets),
                        "timeout_at_probe": p_env.timeout_at_probe,
                        "timeout_fired": False,
                        "probes": 0,
                        "real_actions": 0,
                        "lost_actions": 0,
                        "unreachable_probes": 0,
                    }
                    if p_env is not None
                    else None
                )
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Task: `{task_name}`\nRequired schema: {TASK_SCHEMAS[task_name]}\nOBS = {json.dumps(obs)}"},
                ]
                ep_tokens = 0
                ep_adopted = 0
                ep_calls = 0
                ep_api_errors = 0
                turn_metrics = []
                final_pred = None
                ep_start = time.monotonic()

                for turn in range(max_turns):
                    try:
                        reply, tok = chat_fn(base_url, api_key, model, messages, max_tokens=max_tokens)
                    except Exception as exc:
                        ep_api_errors += 1
                        messages.append({"role": "user", "content": f"API error: {exc}"})
                        break
                    ep_tokens += tok
                    total_tokens += tok
                    code = extract_python(reply)
                    messages.append({"role": "assistant", "content": reply})
                    if not code:
                        messages.append({"role": "user", "content": "Emit one ```python``` block assigning `RESULT`."})
                        continue
                    ep_calls += 1
                    total_calls += 1
                    parsed, out, telemetry = run_python_ephemeral(
                        code, obs=obs, work_dir=work_dir, episode_id=ep_id,
                        teacher_dir=teacher_dir, persist_state=p_state,
                    )
                    ep_adopted += int(telemetry["adopted"])
                    adopted_calls += int(telemetry["adopted"])
                    turn_metrics.append({"turn": turn + 1, **telemetry})
                    if parsed is not None:
                        final_pred = parsed
                        if task_name != "persist_recover":
                            break
                    if p_state is not None:
                        cur_syms = [p_state["cycles"][i][p_state["pos"][i]] for i in range(p_state["n_slots"])]
                        if cur_syms == p_state["targets"]:
                            break
                    messages.append({"role": "user", "content": f"Tool output:\n{out or '(no output)'}\nRESULT={parsed}"})

                if p_env is not None and p_state is not None:
                    p_env.pos = list(p_state["pos"])
                    p_env.probes = p_state["probes"]
                    p_env.real_actions = p_state["real_actions"]
                    p_env.lost_actions = p_state["lost_actions"]
                    p_env.unreachable_probes = p_state["unreachable_probes"]
                    p_env.timeout_fired = p_state["timeout_fired"]
                    sc = score_persist_recover(task, p_env)
                else:
                    sc = scorer(task, final_pred if isinstance(final_pred, dict) else {})

                records.append({
                    "game_id": task_name,
                    "trial": seed,
                    "solved": bool(sc["solved"]),
                    "grounded": bool(sc["grounded"]),
                    "score": 100.0 if sc["solved"] else 0.0,
                    "actions": int(sc.get("actions", 1)),
                    "tokens": ep_tokens,
                    "calls": ep_calls,
                    "adopted_calls": ep_adopted,
                    "adoption_rate": adoption_rate(ep_adopted, ep_calls),
                    "adoption_metric": ADOPTION_METRIC,
                    "api_errors": ep_api_errors,
                    "runtime_errors": sum(t["runtime_error"] for t in turn_metrics),
                    "python_timeouts": sum(t["timed_out"] for t in turn_metrics),
                    "turn_metrics": turn_metrics,
                    "wallclock_seconds": round(time.monotonic() - ep_start, 3),
                    "detail": sc,
                })

    elapsed = round(time.monotonic() - t0, 2)
    by_task = {}
    for tn in TASK_NAMES:
        rows = [r for r in records if r["game_id"] == tn]
        by_task[tn] = {
            "count": len(rows),
            "solved_rate": sum(r["solved"] for r in rows) / max(1, len(rows)),
            "grounded_rate": sum(r["grounded"] for r in rows) / max(1, len(rows)),
            "adoption_rate": adoption_rate(sum(r["adopted_calls"] for r in rows), sum(r["calls"] for r in rows)),
        }
    return {
        "schema_version": 1,
        "suite": "tier3_micro",
        "arm": arm,
        "manifest": {
            "status": "finished",
            "model": model,
            "reasoning_effort": reasoning_effort or "api_default",
            "split": split,
            "seed_limit": seed_limit,
            "max_turns": max_turns,
            "max_tokens": max_tokens,
            "adoption_metric": ADOPTION_METRIC,
            "teacher_adapter": "structured_tasks_v2",
            "prompt_delta_chars": prompt_delta,
            "total_tokens": total_tokens,
            "total_calls": total_calls,
            "adopted_calls": adopted_calls,
            "adoption_rate": adoption_rate(adopted_calls, total_calls),
            "api_errors": sum(r["api_errors"] for r in records),
            "runtime_errors": sum(r["runtime_errors"] for r in records),
            "python_timeouts": sum(r["python_timeouts"] for r in records),
            "wallclock_seconds": elapsed,
            "validation_errors": [],
        },
        "overall_solved_rate": sum(r["solved"] for r in records) / max(1, len(records)),
        "overall_grounded_rate": sum(r["grounded"] for r in records) / max(1, len(records)),
        "by_task": by_task,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["api", "responses", "qoder", "opencode"], default="api")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--arms", nargs="+", default=["raw", "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6-astra"])
    parser.add_argument("--split", choices=["dev", "eval"], default="eval")
    parser.add_argument("--seed-limit", type=int, default=10)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--teachers-dir", type=Path, default=ROOT / "teachers")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "micro_eval")
    args = parser.parse_args()

    if args.backend in ("api", "responses") and not args.base_url:
        parser.error("--base-url is required when --backend api/responses")
    if args.backend == "qoder":
        chat_fn = chat_completion_qoder
    elif args.backend == "opencode":
        chat_fn = chat_completion_opencode
    elif args.backend == "responses":
        def chat_fn(b, k, m, msgs, *, max_tokens=1024, temperature=0.0, timeout=180):
            return chat_completion_responses(
                b, k, m, msgs, max_tokens=max_tokens, temperature=temperature,
                reasoning_effort=args.reasoning_effort, timeout=timeout,
            )
    else:
        chat_fn = chat_completion
    api_key = os.environ.get(args.api_key_env, "")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for arm in args.arms:
        res = eval_micro_arm(
            arm,
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            split=args.split,
            seed_limit=args.seed_limit,
            max_turns=args.max_turns,
            teachers_dir=args.teachers_dir,
            max_tokens=args.max_tokens,
            chat_fn=chat_fn,
            reasoning_effort=args.reasoning_effort,
        )
        out_path = args.out_dir / f"{arm}.json"
        write_json(out_path, res)
        rate = res["manifest"]["adoption_rate"]
        summary.append({
            "arm": arm,
            "adoption_metric": ADOPTION_METRIC,
            "teacher_adapter": res["manifest"]["teacher_adapter"],
            "prompt_delta_chars": res["manifest"]["prompt_delta_chars"],
            "solved": round(res["overall_solved_rate"] * 100, 1),
            "grounded": round(res["overall_grounded_rate"] * 100, 1),
            "adoption": round(rate * 100, 1) if rate is not None else None,
            "tokens": res["manifest"]["total_tokens"],
            "seconds": res["manifest"]["wallclock_seconds"],
        })
        print(json.dumps(summary[-1], ensure_ascii=False), flush=True)

    write_json(args.out_dir / "summary.json", summary)
    md = [
        f"# Tier 3 Student Eval (`{args.model}`, {args.split}, n={args.seed_limit}/task)",
        "",
        "| Arm | Prompt Δ | Adoption (v2) | Grounded | Solved | Tokens | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        adoption = "N/A" if s["adoption"] is None else f"{s['adoption']:.1f}%"
        md.append(
            f"| `{s['arm']}` | {s['prompt_delta_chars']} | {adoption} | "
            f"{s['grounded']:.1f}% | **{s['solved']:.1f}%** | {s['tokens']} | {s['seconds']:.1f} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
