"""Small runtime safeguards and atomic result export; standard library only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import time
from urllib.request import urlopen


def detect_gateway_mode(environ=None, resolve=socket.gethostbyname):
    """Detect whether an evaluation gateway sidecar is active."""
    env = os.environ if environ is None else environ
    forced = str(env.get("ARC3_FORCE_GATEWAY", "")).strip().lower() in {"1", "true"}
    if forced:
        return True, "explicit_gateway_override"
    try:
        resolve("gateway")
    except OSError:
        return False, "offline_no_gateway"
    return True, "gateway_dns"


def write_json(path, data):
    """Atomically write UTF-8 JSON to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def wait_for_model(proc, endpoint, *, timeout, report=print, tail=None,
                   probe=None, clock=time.monotonic, sleep=time.sleep):
    """Do not start an evaluation clock before the model endpoint is healthy."""
    def health():
        with urlopen(endpoint, timeout=5) as response:
            return response.status == 200

    probe = probe or health
    started, last_report = clock(), -120
    while clock() - started < timeout:
        if proc.poll() is not None:
            if tail:
                tail()
            raise RuntimeError(f"Model server exited during startup: {proc.returncode}")
        try:
            if probe():
                return clock() - started
        except Exception:
            pass
        elapsed = clock() - started
        if elapsed - last_report >= 120:
            report(f"Model startup: {elapsed:.0f}s elapsed; evaluation clock has not started")
            if tail:
                tail()
            last_report = elapsed
        sleep(min(3, max(0, timeout - (clock() - started))))
    if tail:
        tail()
    raise RuntimeError("Model startup timed out; no performance result is valid")


def export_benchmark(bm, manifest, path):
    """Export an ARC-AGI-3 benchmark object to schema_version=1 JSON."""
    records = []
    seen = {}
    for run in bm.game_runs:
        data = run.to_json_dict()
        game = data["game_id"]
        trial = seen.get(game, 0)
        seen[game] = trial + 1
        history = data.get("history", [])
        records.append({
            "game_id": game,
            "trial": trial,
            "number_of_levels": data["number_of_levels"],
            "base_actions_per_level": data.get("base_actions_per_level"),
            "actions_per_level": data["actions_per_level"],
            "levels_completed": data["levels_completed"],
            "reported_score": data.get("final_score"),
            "state": data["state"],
            "solver_note": data.get("solver_note"),
            "tokens": data.get("final_generated_tokens") or sum(h.get("generated_tokens", 0) for h in history),
            "wallclock_seconds": data.get("final_wallclock_seconds"),
        })
    write_json(path, {"schema_version": 1, "manifest": manifest, "records": records})
    return records


def validate_records(records, expected_games, expected_passes):
    """Validate completeness, uniqueness, and absence of runtime crashes."""
    errors, seen = [], set()
    counts = {}
    for record in records:
        key = (record["game_id"], record["trial"])
        if key in seen:
            errors.append(f"duplicate result {key}")
        seen.add(key)
        counts[key[0]] = counts.get(key[0], 0) + 1
        state = str(record["state"]).lower()
        note = str(record.get("solver_note") or "").lower()
        if state in {"crashed", "playing", "not_started"} or any(
            word in note for word in ("analyzer failures", "connection refused", "traceback")
        ):
            errors.append(f"runtime failure {key}: {state} {note[:160]}")
    if set(counts) != set(expected_games):
        errors.append("result game set does not match requested game set")
    if any(counts.get(game, 0) != expected_passes for game in expected_games):
        errors.append("missing or extra passes")
    return errors
