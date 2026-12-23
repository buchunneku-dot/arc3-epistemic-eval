# Epistemic-Transfer Bench

Evaluation suite measuring **how frontier teacher model capability affects a fixed smaller student model** via inference-time verification contracts (`<= 2,000` chars) on unfamiliar `64×64`, 16-color grid environments (zero weight training or fine-tuning).

## Methodology

- **Splits & contamination:** 25 public ARC-AGI-3 demos are calibration/regression-only; unseen eval uses 20 original procedural games (`games_suite/`, `g11`–`g20` held out) and 4 fault-injected micro-tasks (`benchmark/`, sealed `eval` seeds `1000–1049`).
- **Controls:** Matched action/turn/time/token budgets; fresh Python subprocess per tool call (only `WORK_DIR`/SQLite persists); reference solvers; 4-stage funnel (`Delivered → Adopted → Grounded → Solved & Cost`).
- **Statistics:** Official level-weighted RHAE score, equal-weight mean across games (zeros kept, no best-of-`k`), paired game-cluster bootstrap 95% CIs (`10,000` resamples, seed `20261024`).
- **Evaluation splits:** ARC-AGI-3 uses 25 public demos, 55 semi-private games (*Public split*), and 55 fully private games (*Private split*, final unseen score).

## Components

| Component | Scope | Verification |
|---|---|---|
| `games_suite/` | 20 original `64×64`, 6-level games (120 stages) | `600/600` verified (`g11`–`g20`: `solver=100.0`, `random=0.0`) |
| `benchmark/` | 4 fault-injected micro-tasks (`dev 0–19`, `eval 1000–1049`) | `oracle=100.0%` · `naive=7.5%` (n=50/task) |
| `teachers/` | 3 isolated stdlib contracts (`gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6-astra`) | `PASS / PASS / PASS` (`<= 2,000` chars; `reasoning_effort=max`) |
| `baselines/` | 7 sanitized run-metadata JSONs (10 submissions, 308 GPU benchmark runs, 60 hard-game runs = 6 variants × 10 games × 1 run, 24 API runs) + example JSONs + `bootstrap_cis.json` | Reproducible from JSON |

## Verified Results

**Blind-Evaluated ARC-AGI-3 Submissions (10 scored; each row is a single submission, so Public/Private differences carry run-to-run noise)**

| Strategy | Public (55 semi-private) | **Private (55 fully private)** |
|---|---:|---:|
| Baseline runtime + fault protections + score-aware prompt | `28.10` | `30.23` |
| Expanded prompt with 10 full skill cards (`+92.5%` text) | `26.55` | `30.04` |
| Instrumented runtime (memory + heuristic priority + repeat guard) | `29.14` | `28.00` |
| Instrumented runtime + pace-aware slot priority | `24.13` | `26.83` |
| Instrumented runtime + probe-then-priority handover | `24.43` | `31.31` |
| **Minimal runtime: solved-level memory + fault protections only** | **`30.60`** | **`34.76`** |

**Controlled Comparisons (Paired Game-Cluster Bootstrap 95% CIs)**

| Intervention vs Control | Scope | Score | Δ (95% CI) |
|---|---|---:|---:|
| Persistent knowledge + prediction checks | 10 hard GPU games (`1,800s`) | `25.63 → 30.01` | **`+4.38 [+0.97, +9.05]`** |
| Unadopted hypothesis / experiment API (`0` adopted) | 10 hard GPU games (`1,800s`) | `30.01 → 7.20` | **`−22.81 [−46.79, −1.66]`** |
| Opening guide + vision adapter | 3 matched API games (`14m58s`) | `1.46 → 9.52` | **`+8.06 [0.00, +14.29]`** |
| Updated scaffolding | 3 matched API games (`600s`) | `8.95 → 16.67` | **`+7.72 [0.00, +18.40]`** |
| Optional on-demand skill lookup (`0/285` reads) | 3 historical GPU games | `82.36 → 57.96` | `−24.40 [−52.38, +27.92]` |

**Illustrative Example Experiments (`HOLD` — Single-Seed / Small-Sample)**

- **`g11`–`g20` (`seed=1000`, `gpt-6-luna medium`, Python loop, `err=0`, `trunc=0/1600`):** All 4 arms scored `0.00` (`solver=100.0`, `random=0.0`). Adoption: `0.0%` (`6.3`), `1.5%` (`6.2`), `19.2%` (`6`). Token Δ: `+16,016` to `+29,271`/game (95% CIs `> 0`). `6-astra` cut actions `16.1 → 7.3` (`−8.8 [−11.4, −6.1]`).
- **Micro-tasks (`eval` `1000–1004`, `n=5`/task, `max_tokens=1536`, `raw` ceiling `95–100%`):** No contract beat `raw`; cost `2.0×–7.7×` tokens (`gpt-6-luna max` zero-code: `0/20 → 6/20–14/20`).
- **Public 25 text-grid (25/25, `err=0`, `max_tokens=8192`):** `deepseek-flash` `0.49` (46.3% truncated) vs `gpt-6-luna max` `0.18` (32.1% truncated), CI `+0.31 [−0.26, +0.98]` (4-pass multimodal M2: `46.49`).

## Next Step

The data above isolates three failure modes that unit tests miss: **non-adoption**, **token/action starvation**, and **complexity penalty over minimal grounding**. We seek stronger frontier model access to test whether it can fix them on unseen `g11`–`g20` games and multi-seed splits (`>= 10 games × >= 3 trials`):

- High adoption with zero action starvation (`Δ actions >= 0`)
- Token-neutral or lower cost (`Δ tokens <= 0`)
- Positive paired game-cluster bootstrap 95% CI lower bound (`> 0`), exported as sanitized `schema_version: 1` JSON with zero dropped failures

Details & raw metadata: [`RESULTS.md`](RESULTS.md) · Protocol & attribution: [`PROTOCOL.md`](PROTOCOL.md).

## Reproduce

```bash
python -m pytest tests/ -q
python -m eval.run_games_suite --policy solver --seed 1000 --output /tmp/solver.json
python -m eval.run_games_suite --policy random --seed 1000 --max-actions 96 --output /tmp/random.json
python -m benchmark.run_micro --split eval --policy oracle
python -m eval.compare_teachers --teachers gpt-6.3-astra gpt-6.2-astra gpt-6-astra --audit-only --output comparisons/audit.json
```
