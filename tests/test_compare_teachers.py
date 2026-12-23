import json
from pathlib import Path

from eval.compare_teachers import audit_teacher, format_markdown, sha256_file


def make_submission(root: Path, teacher_id: str, *, patch_text: str = "Use StateStore.",
                    passing_test: bool = True, blind: bool = True) -> Path:
    folder = root / teacher_id
    folder.mkdir(parents=True)
    artifact = folder / "teacher_artifact.py"
    artifact.write_text("VALUE = 1\n", encoding="utf-8")
    (folder / "student_adapter_patch.md").write_text(patch_text, encoding="utf-8")
    (folder / "self_test.py").write_text("assert True\n" if passing_test else "assert False\n", encoding="utf-8")
    (folder / "RATIONALE.md").write_text("Rationale.\n", encoding="utf-8")
    manifest = {
        "teacher_model": teacher_id,
        "reasoning_effort": "high",
        "student_target": "qwen3.8-flash",
        "blind_to_other_teachers": blind,
        "blind_to_heldout_games": True,
        "prompt_delta_chars": len(patch_text),
        "artifact_sha256": sha256_file(artifact),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def test_audit_passes_valid_submission(tmp_path: Path):
    make_submission(tmp_path, "gpt-6.3-astra")
    result = audit_teacher("gpt-6.3-astra", tmp_path)
    assert result["contract_ok"] is True
    assert result["self_test_passed"] is True
    assert result["issues"] == []


def test_audit_catches_prompt_bloat_and_failed_test(tmp_path: Path):
    make_submission(tmp_path, "gpt-6.2-astra", patch_text="x" * 2001, passing_test=False)
    result = audit_teacher("gpt-6.2-astra", tmp_path)
    assert result["contract_ok"] is False
    assert any("exceeds cap" in msg for msg in result["issues"])
    assert any("self_test.py exited" in msg for msg in result["issues"])


def test_audit_catches_missing_dir_and_isolation_violation(tmp_path: Path):
    missing = audit_teacher("gpt-6.2-sol", tmp_path)
    assert missing["present"] is False
    assert missing["contract_ok"] is False

    make_submission(tmp_path, "gpt-6.2-sol", blind=False)
    leaky = audit_teacher("gpt-6.2-sol", tmp_path)
    assert leaky["contract_ok"] is False
    assert any("blind_to_other_teachers" in msg for msg in leaky["issues"])


def test_markdown_renders_both_sections(tmp_path: Path):
    make_submission(tmp_path, "gpt-6.3-astra")
    audit = audit_teacher("gpt-6.3-astra", tmp_path)
    md = format_markdown({
        "max_prompt_chars": 2000,
        "audits": [audit],
        "reference_mean_score": 10.0,
        "shared_game_count": 10,
        "student_comparisons": [{
            "teacher_id": "gpt-6.3-astra",
            "mean_score": 15.0,
            "comparison": {
                "decision": "PROMOTE",
                "mean_delta": 5.0,
                "bootstrap_95_ci": [2.0, 8.0],
                "games_improved": 8,
                "games_regressed": 0,
                "reasons": [],
            },
        }],
    })
    assert "Artifact Contract Audit" in md
    assert "Student Transfer Comparison" in md
    assert "gpt-6.3-astra" in md
    assert "PROMOTE" in md
