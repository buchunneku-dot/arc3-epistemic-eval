# Protocol, Roadmap & Attribution

## 1. Research Scope

We evaluate how a fixed student uses teacher-written Python helpers at inference time. Each teacher supplies a standard-library implementation and up to 2,000 characters of student instructions. The helpers measure objects, check constraints, record action intent and verify grid differences. Model weights stay fixed.

## 2. Six Research Axes

| Axis | Question | Status |
|---|---|---|
| **Prompt** | Minimal effective contract before overfitting hurts unseen transfer? | Pilot tested |
| **Skill** | Prose vs on-demand vs executable verification primitives? | Pilot tested |
| **Memory** | Checkpointed SQLite state vs ephemeral calls & timeouts? | Pilot tested |
| **Tokens** | Does scaffolding improve score–token efficiency? | Pilot tested |
| **Context** | Which history slices (diffs, hypotheses, counter-evidence) earn their tokens? | Planned |
| **Concurrency** | Slot concurrency × context length × `D′` scheduling trade-off? | Planned |

## 3. Evaluation Standard

- **Splits (`splits.json`, SHA-256 `539df47e713075e94f4945c96186aec3ab25447f7b60aa3c5e38e712089c8e6d`):** `smoke` (2×1), `development` (15×3), `acceptance` (10×3), `full` (25×3).
- **Public vs Private leaderboard:** ARC-AGI-3 splits 135 games into 25 public demos (local dev), 55 semi-private games (*Public LB*, live during competition), and 55 fully private games (*Private LB*, final unseen score revealed post-competition).
- **Contamination & example-experiment status:** All 25 public ARC-AGI-3 games were touched during exploration (`ft09`, `lp85`, `vc33` deeply inspected); they are regression-only. Current `g11`–`g20` (1 seed), Tier 3 (`n=5`/task), and Public 25 text-grid (1 pass) runs are **illustrative example experiments (`HOLD`)** and do **not** yet meet the `>= 10 games × >= 3 trials` promotion gate. Current Tier 3 example runs hit a `raw` ceiling (`95–100%`), and `g11`–`g20` example runs hit a `0.00` score floor.
- **Teacher manifest provenance:** All three `teachers/*/manifest.json` files record `"reasoning_effort": "max"`.
- The archive contains one design per teacher. We need independent designs generated under the same conditions to distinguish teacher capability from variation across designs.
- **Scoring:** Per-level $s_i = \min(115, (b_i/a_i)^2 \cdot 100)$ if cleared ($a_i>0$), else $0$; level-weighted score capped by cleared weight share. Equal-weight macro mean across games; zeros kept in denominator; no best-of-$k$.
- **Promotion guard (`PROMOTE` vs `HOLD`):** `>= 10` games × `>= 3` trials, matched manifest/budgets, equal-weight gain `>= 0.5`, paired game-cluster bootstrap (10,000 resamples, seed `20261024`) 95% CI lower bound `> 0`, no single game `> 50%` of gain, at most 2 games regress `> 2.0`.
- **Integrity:** No duplicate/missing `(game_id, trial)`, no error/crashed states, positive model tokens for owned runs, recomputed score matches within `1e-7`.

### Runtime measurements and interfaces (v2)

**Adoption** is the fraction of submitted Python turns in which at least one public teacher function or method returns normally. Each turn counts once, even if several calls return. Responses without code are excluded. A run with no submitted Python turns has a null rate. Imports, constructors and unreachable references do not count.

The metric ID is `successful_public_call_per_python_turn_v2`. Each entry in `turn_metrics` records outer calls and distinguishes normal returns, exceptions and interrupted attempts. A later Python error or timeout is recorded separately and preserves earlier successful calls. Game records also count actions executed per turn. The [scripted example](comparisons/execution_example.json) illustrates why we evaluate correctness separately.

| Adapter | Observable inputs and supported actions |
|---|---|
| `observed_grid_tools_v2` | Pixel games give every teacher the same interface for memory, bounding boxes and grid comparisons. `OBS`, `obs` and `o` contain the grids and public episode metadata. The student infers object colors and any proposed target. Only `ACTIONS` moves the game. |
| `structured_tasks_v2` | Micro-tasks use the archived teacher instructions. Slot probes can recover an applied action after a lost reply. Submission checks read a fresh copy of the observed board. The task scorer checks the final answer. |

The historical adoption figures in [RESULTS.md](RESULTS.md) count code references. A v2 comparison requires fresh runs of both arms. Resume checks the versions, and the comparison gate blocks promotion across versions.

## 4. Reproduction and planned study

Regenerate the offline example with `python -m eval.demo_transfer --output comparisons/execution_example.json`. For a model run, supply a model ID and set `OPENAI_API_KEY` in the environment. The following command calls the model API and executes generated Python locally. Use an isolated environment for these runs.

```bash
python -m eval.run_games_suite --policy responses --mode python --model YOUR_MODEL --arm gpt-6.3-astra --games g11 --seed 0 --max-decisions 40 --max-actions 96 --max-tokens 4096 --output results/teacher-dev.json
```

Repeat with `--arm raw` and a different output path for the control. The Python game runner caps turns, actions and output tokens per response. It measures total token use and elapsed time. Enforcing a total episode budget remains part of the proposed study.

We will calibrate difficulty on development tasks and freeze the teacher tools before evaluating fresh instances. Previously inspected instances serve as regression cases. For each teacher we plan to report paired changes in task completion, tokens and elapsed time, with uncertainty across games. We will distinguish tool failures from failures to discover rules, reconcile contradictory evidence or finish within budget. Determining whether a returned value influenced a game action still requires additional analysis.

## 5. Attribution

No model weights, competition wheels, credentials, or private submissions are redistributed.

- **Scoring reference:** `arc-agi` / `arcengine` (`EnvironmentScoreCalculator`), installed separately.
- **Tufa Labs Duck Harness:** `github.com/Tufalabs/duck-harness` (`7652836056c59e044f4945c96186aec3ab254169e`).
- **Franzen M2 baseline archive (`baselines/public_m2_calibration.json`):** `github.com/da-fr/arc-agi-3-solution` (Apache-2.0, `10882e332d883af3e61616df8c8a17d03a328a75`) & Kaggle notebook `dfranzen/arc-agi-3-milestone-2-solution` (calibration-only, not claimed as an owned run).
- **`D′` scheduler (`eval/scheduler.py`):** Adapted from Affectify / `tantan0327/arc3-franzen-dprime`.
- **OOD reference (not bundled):** `github.com/definitelynotrussellkirk-bit/arc-agi-parametric-25`.
