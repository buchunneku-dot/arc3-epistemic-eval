import json
from pathlib import Path

from eval.run_student_bench import detect_adoption, eval_micro_arm, extract_python


def test_extract_and_adoption_detection():
    code = extract_python("Thinking...\n```python\nfrom teacher_artifact import Store\nRESULT = {'a': 1}\n```")
    assert code and "Store" in code
    assert detect_adoption(code) is True
    assert detect_adoption("RESULT = {'a': 1}") is False


def test_eval_micro_arm_end_to_end_with_mock_model(tmp_path: Path):
    def mock_chat(base_url, api_key, model, messages, max_tokens=1024):
        user_txt = messages[1]["content"]
        if "`overlay_parse`" in user_txt:
            return (
                "```python\n"
                "cs = [ (r,c) for r,row in enumerate(OBS['grid']) for c,v in enumerate(row) "
                "if v in (OBS['body_color'], OBS['overlay_color']) ]\n"
                "rs=[r for r,_ in cs]; cs_=[c for _,c in cs]\n"
                "RESULT = {'top':min(rs),'left':min(cs_),'height':max(rs)-min(rs)+1,'width':max(cs_)-min(cs_)+1}\n"
                "```",
                50,
            )
        if "`residual_override`" in user_txt:
            return (
                "```python\n"
                "d = OBS['tool_diff']\n"
                "RESULT = {'action':'submit','cells_to_fix':[]} if not d else "
                "{'action':'fix','cells_to_fix':[[x['r'],x['c']] for x in d]}\n"
                "```",
                40,
            )
        return ("```python\nRESULT = {'domains': {}}\n```", 20)

    res = eval_micro_arm(
        "raw",
        base_url="http://unused",
        api_key="",
        model="mock-student",
        split="dev",
        seed_limit=2,
        max_turns=1,
        teachers_dir=Path(__file__).resolve().parent.parent / "teachers",
        chat_fn=mock_chat,
    )
    assert res["manifest"]["status"] == "finished"
    assert res["by_task"]["overlay_parse"]["solved_rate"] == 1.0
    assert res["by_task"]["residual_override"]["solved_rate"] == 1.0
    assert res["manifest"]["total_tokens"] > 0
