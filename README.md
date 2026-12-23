# Epistemic-Transfer Bench

**Can a frontier model teach a smaller agent to test its own assumptions in an unfamiliar environment, without retraining it or increasing the cost of solving the task?**

Building on ARC-AGI-3, we study how agents discover rules, remember evidence and recover from mistakes. This repository is a runnable sample of our long-term research. A teacher model writes small Python tools. We give a fixed student access to those tools and compare its behavior with the same student working unaided.

## What led us here

In a [single-seed pilot across ten games](baselines/games_suite_g11_g20_luna_med.json), giving the student access to three alternative toolkits cost **16,016 to 29,271 extra tokens per game** on average, depending on the toolkit. Across all 40 episodes, the student never cleared a level. On [simpler diagnostic tasks](RESULTS.md), two unaided students solved 19 and 20 of 20 cases respectively.

These extremes make the teachers hard to compare. To understand what happened between receiving a tool and taking an action, we also needed a better measure of tool use. The old evaluator counted references in generated code, even when the code never called the tool.

## How we measure tool use

The [offline example](comparisons/execution_example.json) uses an object whose bottom row changes color on contact. Three scripts see the same grid. The correct height is four cells.

| Student script | Tool returned | Reported height | Correct |
|---|---|---:|---|
| Imports the tool and measures only the body | No | 3 | No |
| Calls the tool but ignores its result | Yes | 3 | No |
| Uses the returned measurement | Yes | 4 | Yes |

We measure adoption as the share of Python turns with at least one successful teacher call. All three toolkits now share a common game interface. We log exceptions and interruptions separately. Whether a returned value influenced the student's next action remains an open question in real runs.

## Proposed Voyager collaboration

We would ask GPT-Ada to design verification and memory tools from examples of failed decisions. Can it help a smaller agent recognize contradictory evidence early enough to change its next action?

We would calibrate difficulty on development tasks, freeze multiple independent designs per teacher, then test each on at least 10 fresh games with 3 trials per game. The student, interface and resource limits would stay fixed. Success means more tasks completed at equal or lower token cost.

We would share paired results, timing and call records with OpenAI, including cases where tools go unused, raise exceptions or return successfully while the agent still fails. These cases give researchers specific behaviors to retest across model releases.

## Run locally

Python 3.10+ · No model API required

```bash
python -m eval.demo_transfer
python -m pip install -r requirements.txt
python -m pytest tests/ -q
python -m eval.run_games_suite --policy solver --seed 0 --output results/solver.json
```

Explore [20 games and 120 levels](games_suite/) with `python -m games_suite.play_suite_web --blind`. The repository also includes [four diagnostic tasks](benchmark/), [three teacher implementations](teachers/), the [evaluation protocol](PROTOCOL.md) and [archived results](RESULTS.md).
