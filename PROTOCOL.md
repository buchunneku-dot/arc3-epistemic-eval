# Protocol, Roadmap & Attribution

## 1. Research Scope

This benchmark evaluates **inference-time agent scaffolding, tool-contract ergonomics, and deterministic state verification** on interactive grid environments:

- No model weights, LoRA adapters, logits, or fine-tuning datasets are created or used.
- Artifacts in `teachers/` are concise (`<= 2,000` char), human-readable Python standard-library verification helpers (bounding-box extraction, constraint checking, SQLite intent journaling, diff-checked submission guards).

## 2. Six Research Axes

| Axis | Question | Status |
|---|---|---|
| **Prompt** | Minimal effective contract before overfitting hurts unseen transfer? | Pilot tested |
| **Skill** | Prose vs on-demand vs executable verification primitives? | Pilot tested |
| **Memory** | Checkpointed SQLite state vs ephemeral calls & timeouts? | Pilot tested |
| **Tokens** | Does scaffolding improve score–token efficiency? | Pilot tested |
| **Context** | Which history slices (diffs, hypotheses, counter-evidence) earn their tokens? | Planned |
| **Concurrency** | Slot concurrency × context length × `D′` scheduling trade-off? | Planned |

## 3. Evaluation Standard (v1, Frozen)

- **Splits (`splits.json`, SHA-256 `539df47e713075e94f4945c96186aec3ab25447f7b60aa3c5e38e712089c8e6d`):** `smoke` (2×1), `development` (15×3), `acceptance` (10×3), `full` (25×3).
- **Public vs Private leaderboard:** ARC-AGI-3 splits 135 games into 25 public demos (local dev), 55 semi-private games (*Public LB*, live during competition), and 55 fully private games (*Private LB*, final unseen score revealed post-competition).
- **Contamination & example-experiment status:** All 25 public ARC-AGI-3 games were touched during exploration (`ft09`, `lp85`, `vc33` deeply inspected); they are regression-only. Current `g11`–`g20` (1 seed), Tier 3 (`n=5`/task), and Public 25 text-grid (1 pass) runs are **illustrative example experiments (`HOLD`)** and do **not** yet meet the `>= 10 games × >= 3 trials` promotion gate. Current Tier 3 example runs hit a `raw` ceiling (`95–100%`), and `g11`–`g20` example runs hit a `0.00` score floor.
- **Teacher manifest provenance:** `teachers/*/manifest.json` sets `"reasoning_effort": "max"` with `"reasoning_effort_source": "operator_reported"` (the original generated manifests omitted this field).
- **Scoring:** Per-level $s_i = \min(115, (b_i/a_i)^2 \cdot 100)$ if cleared ($a_i>0$), else $0$; level-weighted score capped by cleared weight share. Equal-weight macro mean across games; zeros kept in denominator; no best-of-$k$.
- **Promotion guard (`PROMOTE` vs `HOLD`):** `>= 10` games × `>= 3` trials, matched manifest/budgets, equal-weight gain `>= 0.5`, paired game-cluster bootstrap (10,000 resamples, seed `20261024`) 95% CI lower bound `> 0`, no single game `> 50%` of gain, at most 2 games regress `> 2.0`.
- **Integrity:** No duplicate/missing `(game_id, trial)`, no error/crashed states, positive model tokens for owned runs, recomputed score matches within `1e-7`.

## 4. Feedback Commitment (`schema_version: 1`)

- **Manifest:** `status`, `model`, `harness_version`, `hardware`, `context_window`, `solve_budget_seconds`, `profile`, `split_hash`, `passes`, `prompt_delta_chars`, `total_tokens`, `wallclock_seconds`, `validation_errors`.
- **4-Stage Funnel:** `Delivered %` → `Adopted %` → `Grounded %` → `Solved % & Cost` (tokens, wall-clock, game-cluster 95% CI).
- **Failure Tags:** `(a)` rule/goal not found · `(b)` mis-measured / diff contradiction · `(c)` budget/execution exhausted · `(d)` tool/env/timeout failure (reported separately).

## 5. Attribution

No model weights, competition wheels, credentials, or private submissions are redistributed.

- **Scoring reference:** `arc-agi` / `arcengine` (`EnvironmentScoreCalculator`), installed separately.
- **Tufa Labs Duck Harness:** `github.com/Tufalabs/duck-harness` (`7652836056c59e044f4945c96186aec3ab254169e`).
- **Franzen M2 baseline archive (`baselines/public_m2_calibration.json`):** `github.com/da-fr/arc-agi-3-solution` (Apache-2.0, `10882e332d883af3e61616df8c8a17d03a328a75`) & Kaggle notebook `dfranzen/arc-agi-3-milestone-2-solution` (calibration-only, not claimed as an owned run).
- **`D′` scheduler (`eval/scheduler.py`):** Adapted from Affectify / `tantan0327/arc3-franzen-dprime`.
- **OOD reference (not bundled):** `github.com/definitelynotrussellkirk-bit/arc-agi-parametric-25`.
