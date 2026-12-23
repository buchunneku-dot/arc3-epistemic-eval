"""Scripted demonstration of tool execution and answer checking. Runs offline."""
import argparse
from pathlib import Path
import tempfile

from benchmark.tasks import generate_overlay_parse, score_overlay_parse
from .run_student_bench import run_python_ephemeral
from .runtime import write_json


def example():
    task = generate_overlay_parse(0)
    teacher = Path(__file__).resolve().parents[1] / "teachers" / "gpt-6.3-astra"
    # The body alone misses a row whose color changed at the contact edge.
    body_only = """from teacher_artifact import overlay_bbox as measure
cells = [(r, c) for r, row in enumerate(OBS['grid'])
         for c, v in enumerate(row) if v == OBS['body_color']]
rows, cols = zip(*cells)
RESULT = dict(top=min(rows), left=min(cols), height=max(rows)-min(rows)+1, width=max(cols)-min(cols)+1)
"""
    call = "measure(OBS['grid'], OBS['body_color'], OBS['overlay_color'])"
    snippets = {"import_only": body_only, "result_ignored": body_only + call,
                "result_used": body_only + "RESULT = " + call}
    rows = []
    with tempfile.TemporaryDirectory(prefix="transfer_demo_") as tmp:
        for name, code in snippets.items():
            result, output, telemetry = run_python_ephemeral(
                code, obs=task["observation"], work_dir=Path(tmp), episode_id="demo",
                teacher_dir=teacher,
            )
            if telemetry["runtime_error"]:
                raise RuntimeError(output)
            rows.append({"case": name, "result": result, "execution": telemetry,
                         "task_check": score_overlay_parse(task, result)})
    return {"kind": "scripted_interface_demo", "model_called": False,
            "task": "overlay_parse", "split": "dev", "seed": 0,
            "grid": ["".join(map(str, row)) for row in task["observation"]["grid"]],
            "expected": task["oracle"], "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = example()
    if args.output:
        write_json(args.output, result)
    print("Offline scripted example | 1 = body, 2 = contact edge, 3 = decoy")
    print(*result["grid"], sep="\n")
    print(f"Expected height {result['expected']['height']}")
    for row in result["cases"]:
        print(f"{row['case']:15} adopted={str(row['execution']['adopted']):5} "
              f"height={row['result']['height']}  solved={row['task_check']['solved']}")


if __name__ == "__main__":
    main()
