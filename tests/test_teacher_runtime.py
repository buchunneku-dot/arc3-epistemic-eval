import json
from pathlib import Path

import pytest

from eval.run_games_suite import build_python_system, run_game_python_turn, run_python_llm_game
from eval.run_student_bench import eval_micro_arm, run_python_ephemeral
from eval.teacher_runtime import ADOPTION_METRIC, GAME_CONTRACT

TEACHERS = Path(__file__).resolve().parents[1] / "teachers"
IDS = ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6-astra"]
OBS = {"grid": [[0, 0, 0], [0, 1, 2], [0, 0, 0]], "body_color": 1, "overlay_color": 2}


def micro(code, work_dir, teacher="gpt-6.3-astra", **kwargs):
    return run_python_ephemeral(
        code, obs=OBS, work_dir=work_dir, episode_id="test",
        teacher_dir=TEACHERS / teacher if teacher else None, **kwargs,
    )


@pytest.mark.parametrize("code", [
    "# teacher_artifact\nRESULT = {}",
    "import teacher_artifact\nRESULT = {}",
    "from teacher_artifact import Store\ns = Store(db_path, episode_id)\nRESULT = {}",
    "if False:\n    teacher_artifact.overlay_bbox([], 1, 2)\nRESULT = {}",
])
def test_mentions_imports_constructors_and_unreachable_calls_are_not_adoption(tmp_path, code):
    _, _, metric = micro(code, tmp_path)
    assert not metric["runtime_error"]
    assert not metric["adopted"]
    assert metric["teacher_calls_started"] == 0


@pytest.mark.parametrize("teacher", IDS)
def test_aliased_successful_call_is_counted_once(tmp_path, teacher):
    result, _, metric = micro(
        "from teacher_artifact import overlay_bbox as measure\n"
        "RESULT = measure(OBS['grid'], 1, 2)", tmp_path, teacher,
    )
    assert result["width"] == 2
    assert metric["adopted"]
    assert metric["teacher_calls_succeeded"] == 1
    assert metric["metric"] == ADOPTION_METRIC


@pytest.mark.parametrize("caught", [False, True])
def test_failed_call_is_attempted_but_not_adopted(tmp_path, caught):
    code = "from teacher_artifact import overlay_bbox as measure\n"
    if caught:
        code += "try:\n    measure([], 1, 2)\nexcept ValueError:\n    RESULT = {}"
    else:
        code += "RESULT = measure([], 1, 2)"
    _, _, metric = micro(code, tmp_path)
    assert metric["teacher_calls_started"] == metric["teacher_calls_failed"] == 1
    assert not metric["adopted"]
    assert metric["runtime_error"] is not caught


def test_successful_use_and_later_execution_error_are_separate(tmp_path):
    _, _, metric = micro(
        "from teacher_artifact import Store\n"
        "s = Store(db_path, episode_id)\ns.put('fact', 1)\nraise ValueError('later')", tmp_path,
    )
    assert metric["adopted"] and metric["runtime_error"]
    assert metric["teacher_calls_succeeded"] == 1


def test_timeout_preserves_incomplete_attempt(tmp_path):
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "teacher_artifact.py").write_text("import time\ndef hang(): time.sleep(10)\n")
    _, _, metric = run_python_ephemeral(
        "import teacher_artifact\nteacher_artifact.hang()", obs=OBS, work_dir=tmp_path,
        episode_id="timeout", teacher_dir=teacher, timeout=1,
    )
    assert metric["timed_out"] and metric["runtime_error"]
    assert metric["teacher_calls_incomplete"] == 1
    assert not metric["adopted"]


def test_raw_arm_does_not_count_student_functions_with_teacher_names(tmp_path):
    _, _, metric = micro("def Store(): return {}\nRESULT = Store()", tmp_path, None)
    assert not metric["adopted"] and not metric["runtime_error"]


def test_no_submitted_code_has_no_rate():
    report = eval_micro_arm(IDS[0], base_url="", api_key="", model="mock", split="dev",
                            seed_limit=1, max_turns=1, teachers_dir=TEACHERS,
                            chat_fn=lambda *a, **k: ("no code", 10))
    assert report["manifest"]["adoption_rate"] is None
    assert all(row["adoption_rate"] is None for row in report["by_task"].values())


@pytest.mark.parametrize("teacher, call", [
    ("gpt-6.3-astra", "from teacher_artifact import guarded_submit\nRESULT = guarded_submit(read_fresh_obs, submit)"),
    ("gpt-6-astra", "RESULT = g.submit()"),
])
def test_residual_submit_uses_fresh_board(tmp_path, teacher, call):
    obs = {"board": [[1]], "target": [[1]], "tool_diff": []}
    result, output, metric = run_python_ephemeral(
        "OBS['board'][0][0] = 0\n" + call, obs=obs, work_dir=tmp_path,
        episode_id="residual", teacher_dir=TEACHERS / teacher,
    )
    assert not metric["runtime_error"], output
    assert result["action"] == "submit" and metric["teacher_calls_succeeded"] == 1


@pytest.mark.parametrize("teacher_id", IDS)
def test_game_adapter_observations_memory_geometry_and_check_across_processes(tmp_path, teacher_id):
    prompt, folder, size = build_python_system(teacher_id, TEACHERS)
    assert "env.step_slot" not in prompt and "g.probe" not in prompt
    assert size == len(GAME_CONTRACT) <= 2000
    args = dict(
        grid=OBS["grid"], prev_grid=None, available_actions=[1], level=1,
        num_levels=6, levels_completed=0, actions_used=0, max_actions=96,
        work_dir=tmp_path, episode_id="game", teacher_dir=folder,
    )
    actions, output, metric = run_game_python_turn(
        "assert OBS is obs is o\nassert OBS['grid'] == GRID\nassert 'target' not in OBS\n"
        "teacher.remember('x', 42)\n"
        "assert teacher.box(GRID, 1, 2)['width'] == 2\n"
        "assert teacher.check([[1]], [[1]], 0)['action'] == 'submit'\n"
        "assert teacher.check([[1]], [[0]], 0) == {'action':'reobserve','cells_to_fix':[]}\n"
        "ACTIONS = [{'action': 'UP'}]", **args,
    )
    assert not metric["runtime_error"], output
    assert actions == [{"action": "UP"}]
    assert metric["teacher_calls_succeeded"] == 4  # Nested storage/check functions do not inflate counts.
    _, output, metric = run_game_python_turn(
        "assert teacher.recall('x') == 42\nACTIONS = []", **args,
    )
    assert not metric["runtime_error"], output
    assert metric["teacher_calls_succeeded"] == 1


def test_structured_probe_callbacks_recover_timeout_without_replaying(tmp_path):
    state = dict(n_slots=1, cycles=[["a", "b", "c"]], pos=[0], targets=["c"],
                 timeout_at_probe=1, timeout_fired=False, probes=0, real_actions=0,
                 lost_actions=0, unreachable_probes=0)
    first, output, metric = micro("RESULT = g.probe(0)", tmp_path, "gpt-6-astra", persist_state=state)
    assert not metric["runtime_error"], output
    assert first["status"] == "needs_recovery" and state["real_actions"] == 1
    second, output, metric = micro("RESULT = g.resume()", tmp_path, "gpt-6-astra", persist_state=state)
    assert not metric["runtime_error"], output
    assert second["status"] == "reconciled" and state["real_actions"] == 1
    third, output, metric = micro("RESULT = g.probe(0)", tmp_path, "gpt-6-astra", persist_state=state)
    assert not metric["runtime_error"], output
    assert third["after"] == ["c"] and state["real_actions"] == 2


def test_game_episode_exports_executed_call_and_action_metrics(monkeypatch):
    monkeypatch.setattr("eval.run_games_suite.call_llm", lambda *a, **k: (
        "```python\nteacher.remember('seen', True)\nACTIONS = [{'action':'UP'}]\n```", 20, 0, "stop",
    ))
    record = run_python_llm_game(
        "g11", 0, arm=IDS[0], teachers_dir=TEACHERS, api_mode="chat", base_url="unused",
        api_key="", model="mock", reasoning_effort=None, max_decisions=1, max_actions=5, max_tokens=128,
    )
    assert record["code_calls"] == record["adopted_calls"] == 1
    assert record["adoption_rate"] == 1.0
    assert record["runtime_errors"] == record["api_errors"] == 0
    assert record["turn_metrics"][0]["actions_executed"] == 1


def test_resume_rejects_legacy_measurement_before_any_model_call(tmp_path, monkeypatch):
    from eval.run_games_suite import main
    previous = tmp_path / "legacy.json"
    previous.write_text(json.dumps({"manifest": {
        "policy": "responses", "mode": "python", "model": "mock", "arm": "raw",
        "seed": 1000, "max_actions": 96, "max_tokens": 4096, "max_decisions": 20,
        "reasoning_effort": "api_default",
    }, "records": []}))
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-value")
    monkeypatch.setattr("sys.argv", [
        "runner", "--policy", "responses", "--mode", "python", "--model", "mock",
        "--resume-from", str(previous), "--output", str(tmp_path / "output.json"),
    ])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not (tmp_path / "output.json").exists()
