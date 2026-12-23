"""Local side-by-side audit and student-transfer comparison for teacher models.

Audits each isolated `teachers/<teacher-id>/` submission against the benchmark
contract and optionally compares fixed-student (`qwen3.8-flash`) evaluation
JSONs against a raw baseline using paired game-cluster bootstrap checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .evaluate import compare, load_records, summarize
from .runtime import write_json

DEFAULT_TEACHERS = ("gpt-6.3-astra", "gpt-6.2-astra", "gpt-6-astra")
REQUIRED_FILES = (
    "teacher_artifact.py",
    "student_adapter_patch.md",
    "self_test.py",
    "RATIONALE.md",
    "manifest.json",
)
MAX_PROMPT_DELTA_CHARS = 2000


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_teacher(teacher_id: str, teachers_dir: Path, *, max_prompt_chars: int = MAX_PROMPT_DELTA_CHARS,
                  run_self_test: bool = True, timeout: int = 30) -> dict:
    """Validate one teacher submission folder against the frozen contract."""
    folder = teachers_dir / teacher_id
    issues: list[str] = []
    if not folder.is_dir():
        return {
            "teacher_id": teacher_id,
            "present": False,
            "contract_ok": False,
            "prompt_delta_chars": None,
            "artifact_sha256": None,
            "self_test_passed": False,
            "reasoning_effort": None,
            "issues": ["missing teacher directory"],
        }

    missing = [name for name in REQUIRED_FILES if not (folder / name).is_file()]
    if missing:
        issues.append(f"missing files: {', '.join(missing)}")

    patch_path = folder / "student_adapter_patch.md"
    prompt_chars = len(patch_path.read_text(encoding="utf-8")) if patch_path.is_file() else None
    if prompt_chars is not None and prompt_chars > max_prompt_chars:
        issues.append(f"student_adapter_patch.md exceeds cap ({prompt_chars} > {max_prompt_chars} chars)")

    artifact_path = folder / "teacher_artifact.py"
    artifact_sha = sha256_file(artifact_path) if artifact_path.is_file() else None

    manifest = {}
    manifest_path = folder / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            issues.append(f"invalid manifest.json: {exc}")
        else:
            if manifest.get("teacher_model") != teacher_id:
                issues.append(f"manifest teacher_model mismatch: {manifest.get('teacher_model')!r}")
            recorded_sha = manifest.get("artifact_sha256")
            if artifact_sha and recorded_sha and recorded_sha != artifact_sha:
                issues.append("manifest artifact_sha256 does not match teacher_artifact.py")
            if manifest.get("blind_to_other_teachers") is not True:
                issues.append("manifest blind_to_other_teachers must be true")
            if manifest.get("blind_to_heldout_games") is not True:
                issues.append("manifest blind_to_heldout_games must be true")
            recorded_chars = manifest.get("prompt_delta_chars")
            if prompt_chars is not None and recorded_chars is not None and recorded_chars != prompt_chars:
                issues.append(f"manifest prompt_delta_chars ({recorded_chars}) != actual ({prompt_chars})")

    self_test_passed = False
    self_test_path = folder / "self_test.py"
    if run_self_test and self_test_path.is_file():
        try:
            proc = subprocess.run(
                [sys.executable, str(self_test_path)],
                cwd=str(folder),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            self_test_passed = proc.returncode == 0
            if not self_test_passed:
                issues.append(f"self_test.py exited {proc.returncode}")
        except subprocess.TimeoutExpired:
            issues.append(f"self_test.py timed out after {timeout}s")

    return {
        "teacher_id": teacher_id,
        "present": True,
        "contract_ok": not issues,
        "prompt_delta_chars": prompt_chars,
        "artifact_sha256": artifact_sha,
        "self_test_passed": self_test_passed,
        "reasoning_effort": manifest.get("reasoning_effort"),
        "issues": issues,
    }


def parse_run_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected TEACHER_ID=PATH_TO_RESULTS_JSON")
    teacher_id, path_str = value.split("=", 1)
    return teacher_id.strip(), Path(path_str.strip())


def format_markdown(report: dict) -> str:
    lines = [
        "# Teacher-to-Student Local Comparison",
        "",
        f"Prompt-delta cap: **{report['max_prompt_chars']} chars**",
        "",
        "## 1. Artifact Contract Audit",
        "",
        "| Teacher | Present | Effort | Prompt Δ chars | Self-Test | Contract | Issues |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for row in report["audits"]:
        present = "yes" if row["present"] else "no"
        effort = row["reasoning_effort"] or "-"
        chars = str(row["prompt_delta_chars"]) if row["prompt_delta_chars"] is not None else "-"
        st = "PASS" if row["self_test_passed"] else ("FAIL" if row["present"] else "-")
        ok = "PASS" if row["contract_ok"] else "FAIL"
        issues = "; ".join(row["issues"]) if row["issues"] else "-"
        lines.append(f"| `{row['teacher_id']}` | {present} | {effort} | {chars} | {st} | {ok} | {issues} |")

    if report.get("student_comparisons"):
        lines += [
            "",
            "## 2. Student Transfer Comparison (Paired vs Raw Baseline)",
            "",
            f"Reference (`raw`) mean score: **{report['reference_mean_score']:.4f}** "
            f"across **{report['shared_game_count']}** shared games.",
            "",
            "| Teacher | Student Mean | Δ vs Raw | 95% Cluster CI | Improved / Regressed | Decision | Reasons |",
            "|---|---:|---:|---|---:|---:|---|",
        ]
        for row in report["student_comparisons"]:
            comp = row["comparison"]
            ci = comp.get("bootstrap_95_ci")
            ci_str = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "-"
            delta = f"{comp['mean_delta']:+.2f}" if "mean_delta" in comp else "-"
            imp = f"{comp.get('games_improved', 0)} / {comp.get('games_regressed', 0)}"
            reasons = "; ".join(comp.get("reasons", [])) or "-"
            lines.append(
                f"| `{row['teacher_id']}` | {row['mean_score']:.4f} | {delta} | {ci_str} | "
                f"{imp} | **{comp['decision']}** | {reasons} |"
            )

    lines += [
        "",
        "*Note: Only matched-budget, finished student runs on identical game lists can trigger `PROMOTE`.*",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers-dir", type=Path, default=Path(__file__).resolve().parent.parent / "teachers")
    parser.add_argument("--teachers", nargs="+", default=list(DEFAULT_TEACHERS))
    parser.add_argument("--max-prompt-chars", type=int, default=MAX_PROMPT_DELTA_CHARS)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--skip-self-test", action="store_true")
    parser.add_argument("--reference", type=Path, help="Raw student baseline JSON (schema_version=1)")
    parser.add_argument("--run", action="append", type=parse_run_arg, default=[],
                        help="Teacher student run as TEACHER_ID=RESULTS_JSON")
    parser.add_argument("--min-passes", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    audits = [
        audit_teacher(
            tid,
            args.teachers_dir,
            max_prompt_chars=args.max_prompt_chars,
            run_self_test=not args.skip_self_test,
        )
        for tid in args.teachers
    ]

    report: dict = {
        "max_prompt_chars": args.max_prompt_chars,
        "audits": audits,
        "student_comparisons": [],
    }

    if not args.audit_only and args.reference and args.run:
        ref_summary = summarize(load_records(args.reference))
        shared = set(ref_summary["games"])
        loaded = []
        for tid, rpath in args.run:
            cand_summary = summarize(load_records(rpath))
            shared &= set(cand_summary["games"])
            loaded.append((tid, cand_summary))
        shared_games = sorted(shared)
        report["reference_mean_score"] = ref_summary["mean_score"]
        report["shared_game_count"] = len(shared_games)
        for tid, cand_summary in loaded:
            comp = compare(ref_summary, cand_summary, shared_games, min_passes=args.min_passes)
            report["student_comparisons"].append({
                "teacher_id": tid,
                "mean_score": cand_summary["mean_score"],
                "trial_count": cand_summary["trial_count"],
                "comparison": comp,
            })

    write_json(args.output, report)
    md_path = args.output.with_suffix(".md")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    print(json.dumps({
        "audits": {r["teacher_id"]: ("PASS" if r["contract_ok"] else "FAIL") for r in audits},
        "compared": len(report["student_comparisons"]),
        "report": str(md_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
