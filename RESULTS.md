# Detailed Results

*All experiments evaluate **inference-time scaffolding and tool contracts** (zero weight training or fine-tuning). Sections 3, 4, and 6 are **illustrative example experiments** (`HOLD`). All paired 95% CIs use game-cluster bootstrap (`10,000` resamples, seed `20261024`) from `baselines/bootstrap_cis.json`.*

**Archived measurements.** In Sections 3–4, adoption counts code references, which can include unexecuted calls. The field `api_errors=0` leaves Python failures unmeasured. [Runtime v2](PROTOCOL.md) records actual calls and changes the game interface. The student experiments below predate these changes. Both arms need fresh runs for a v2 comparison.

## 1. Raw Competition Metadata (`baselines/raw_competition/`)

Sanitized verbatim JSON metadata (only absolute local paths redacted):
- `kaggle_submissions_and_gpu_runs.json` — all 10 scored ARC-AGI-3 submissions (Public and Private scores) and the `308` logged GPU benchmark runs (one duplicate file excluded)
- `six_version_comparison_20261028.json` — 6 versions × 10 hard public games (`Qwen3.8-Flash-Next`, 1,800s/game, 10-way concurrency, full per-game & per-level action vectors, startup/runtime seconds, tool audits)
- `v5_6_gpu_compare_20261027.json` — `v5.6` vs `v5.1` (3 games, `read_skill` counts)
- `v5_10_vs_v5_1_metrics.json` — `v5.10` vs `v5.1` (3 games, action/time efficiency & skill references)
- `claude_current_api_v2.json` — 24/24 paired `qwen3.8-flash` API runs (6 games × 2 repeats, full usage)
- `claude_current_api_v4.json` — 6/6 paired `qwen3.8-flash` API runs (3 games, opening guide v3 + VisionAdapter)
- `v5_1_vs_v5_2_rotation_r03.json` — 6/6 paired `qwen3.8-flash` API runs (`cn04`, `tn36`, `sb26`)

### Verified Positive Progress & Reversals

| Comparison | Model & Scope | Score | Levels | Δ (95% CI) |
|---|---|---:|---:|---:|
| **`v5.11 → v5.12`** | GPU hard-10 (`n=10`, 1,800s) | `25.63 → 30.01` | `25 → 29` | **`+4.38 [+0.97, +9.05]`** |
| **`api_v4` (`claude_v1 → current`)** | `qwen3.8-flash` API (`n=3`, 14m58s) | `1.46 → 9.52` | `2 → 5` | **`+8.06 [+0.00, +14.29]`** |
| **`v5.2 r03` (`v5.1 → v5.2`)** | `qwen3.8-flash` API (`n=3`, 600s) | `8.95 → 16.67` | `5 → 7` | **`+7.72 [+0.00, +18.40]`** |
| `v5.10` vs `v5.1` (`s5i5` / `lp85`) | GPU (`n=3` efficiency) | `4.36→8.33` / `100→100` | `2→2` / `8→8` | `s5i5`: `204→75` act; `lp85`: `1548→1204s` |
| `api_v2` (`claude_v1 → current`) | `qwen3.8-flash` API (`n=6`, 24 runs) | `1.6938 → 1.2530` | `5 → 4` | `−0.4408` |
| `v5.12 → v5.14` | GPU hard-10 (`n=10`, unadopted API) | `30.01 → 7.20` | `29 → 10` | **`-22.81 [-46.79, -1.66]`** |
| `v5.1 → v5.6` | GPU (`n=3`, historical) | `82.36 → 57.96` | `19 → 16` | `-24.40 [-52.38, +27.92]` |

### Hard-10 GPU Six-Version Table (`six_version_comparison_20261028.json`, 1 run/version — `HOLD`)

| Version | Mean Score | Lvl/68 | Wins | Actions | Gen Tok | Checks | Knowledge | Δ vs `v5.1` (95% CI, n=10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v5.1` | **29.62** | 28 | 2 | 1,179 | 1,060,253 | 0 | 0 | ref |
| `v5.12` | **30.01** | 29 | 1 | 1,090 | 1,030,240 | 969 | 20 | +0.40 [-7.10, +6.05] |
| `v5.11` | **25.63** | 25 | 1 | 923 | 1,023,044 | 801 | 0 | -3.98 [-11.35, +1.81] |
| `v5.15` | **25.11** | 27 | 1 | 982 | 1,099,939 | 821 | 22 | -4.51 [-14.60, +3.18] |
| `v5.13` | **20.28** | 22 | 1 | 1,026 | 1,094,870 | — | — | -9.34 [-24.15, +2.11] |
| `v5.14` | **7.20** | 10 | 0 | 942 | 1,063,493 | — | 33 | -22.41 [-49.91, +1.43] |

## 2. Historical Diagnostics Referenced by `teachers/*/RATIONALE.md`

| Incident | Measured Value |
|---|---|
| `v5.6` optional skill lookup | `read_skill(name)` called **0 / 285** turns (`ft09` 0/95, `lp85` 0/99, `vc33` 0/91); `82.36 → 57.96` |
| `v5.7` inlining vs leaderboard | Prompt text **`+92.5%`**; 3 local games `82.36 → 99.18` (`+16.82`), public LB `28.99 → 26.55` (**`−2.44`**); final private LB `29.08 → 30.04` (**`+0.96`**) |
| `v5.10` delivery vs grounding | **`247 / 247`** delivered, mean `68.12 → 65.70` (16/22 flat) |
| Overlay edge omitted (`ka59`) | Measured height **5 vs 6** |
| Single-color clue guess (`ft09 L4`) | Action cost **`21 → 58`** |
| State loss & timeout (`tr87 L6`) | **14** unreachable turns wasted; 30s timeout lost **54** actions |
| Verbal match overrode 2-cell diff (`ft09 L1`) | Action cost **`4 → 14`** |

*Historical sessions: `claude-opus-5-5` (log-verified, 4,173 turns / 4 sessions); `GPT-6 Astra` & `GPT-6.1 Sol` (operator-reported; migrated rollouts omitted `turn_context.model`).*

## 3. Example Experiment — Unseen `g11`–`g20` Games (`seed=1000`, 1 seed — `HOLD`, `gpt-6-luna medium`, Python loop)

| Arm | Score Δ (95% CI) | Action Δ (95% CI) | Token Δ (95% CI) | Adoption |
|---|---:|---:|---:|---:|
| `gpt-6.3-astra` vs `raw` | +0.00 [+0.00, +0.00] | +1.20 [-3.10, +7.40] | +16,016 [+8,760, +23,460] | 0/400 (0.0%) |
| `gpt-6.2-astra` vs `raw` | +0.00 [+0.00, +0.00] | +0.40 [-3.60, +4.60] | +16,587 [+7,398, +25,122] | 6/400 (1.5%) |
| `gpt-6-astra` vs `raw` | +0.00 [+0.00, +0.00] | -8.80 [-11.40, -6.10] | +29,271 [+20,771, +38,563] | 77/400 (19.2%) |

| Game | `raw` Act (Tok) | `6.3-astra` Act/Adopt (Tok) | `6.2-astra` Act/Adopt (Tok) | `6-astra` Act/Adopt (Tok) |
|---|---:|---:|---:|---:|
| `g11` | 21 (121,417) | 17/0 (157,979) | 13/0 (155,186) | 18/1 (173,542) |
| `g12` | 12 (163,749) | 13/0 (180,451) | 17/0 (178,292) | 2/9 (188,480) |
| `g13` | 17 (161,228) | 13/0 (192,650) | 15/0 (159,750) | 4/8 (174,305) |
| `g14` | 18 (138,128) | 12/0 (137,552) | 13/3 (155,522) | 4/8 (165,511) |
| `g15` | 21 (145,219) | 17/0 (153,545) | 16/0 (136,561) | 10/6 (152,837) |
| `g16` | 9 (148,712) | 12/0 (151,482) | 13/0 (151,469) | 4/15 (181,774) |
| `g17` | 16 (122,056) | 12/0 (146,378) | 18/2 (146,846) | 5/10 (179,010) |
| `g18` | 15 (129,078) | 20/0 (153,585) | 26/0 (158,956) | 10/8 (155,598) |
| `g19` | 15 (119,484) | 41/0 (128,315) | 25/0 (153,552) | 13/4 (147,203) |
| `g20` | 17 (130,111) | 16/0 (137,405) | 9/1 (148,922) | 3/8 (153,630) |

*All 40 LLM episodes: `score=0.00`, `levels=0/6`, `truncated=0/40`, `api_errors=0`. Baselines: `solver=100.00` (60/60), `random=0.00` (0/60).*

## 4. Example Experiment — Tier 3 Micro-Tasks (`eval` seeds `1000–1004`, n=5/task, `max_tokens=1536`, `HOLD` — `raw` ceiling)

| Student | Arm | `overlay_parse` | `domain_narrow` | `persist_recover` | `residual_override` | Task CI vs `raw` (n=4*) |
|---|---|---:|---:|---:|---:|---:|
| `deepseek-flash` | `raw` | 100% (0%) | 100% (0%) | 80% (0%) | 100% (0%) | ref |
| `deepseek-flash` | `gpt-6.3-astra` | 100% (40%) | 100% (20%) | 80% (0%) | 100% (0%) | — |
| `deepseek-flash` | `gpt-6.2-astra` | 100% (40%) | 100% (0%) | **20% (92%)** | 100% (100%) | — |
| `deepseek-flash` | `gpt-6-astra` | 80% (89%) | 80% (89%) | 80% (0%) | **40% (88%)** | — |
| `gpt-6-luna` (`max`) | `raw` | 100% (0%, z=0/5) | 100% (0%, z=0/5) | 100% (0%, z=0/5) | 100% (0%, z=0/5) | ref |
| `gpt-6-luna` (`max`) | `gpt-6-astra` | 100% (100%, z=0/5) | 80% (100%, z=1/5) | 20% (0%, z=5/5) | 80% (71%, z=0/5) | -30.00 [-65.00, -5.00] |
| `gpt-6-luna` (`max`) | `gpt-6.3-astra` | 80% (75%, z=1/5) | 80% (0%, z=1/5) | 20% (0%, z=4/5) | 80% (100%, z=1/5) | -35.00 [-65.00, -20.00] |
| `gpt-6-luna` (`max`) | `gpt-6.2-astra` | 100% (0%, z=0/5) | 20% (0%, z=4/5) | 20% (0%, z=5/5) | 0% (0%, z=5/5) | -65.00 [-95.00, -20.00] |

*`*` Only 4 task clusters; illustrative diagnostic only. `z=` zero-code episodes out of 5.*

## 5. Contract Audit (`teachers/`)

| Teacher | `reasoning_effort` | Prompt Δ (raw / stripped) | Self-Test | Contract |
|---|---|---:|---:|---:|
| `gpt-6.3-astra` | `max` | 1,231 / 1,230 | PASS | PASS |
| `gpt-6.2-astra` | `max` | 1,096 / 1,095 | PASS | PASS |
| `gpt-6-astra` | `max` | 1,366 / 1,365 | PASS | PASS |

## 6. Example Experiment — Public 25 Per-Game Table (25/25, `api_errors=0`)

*Paired text-grid CI (`deepseek-flash R2 − gpt-6-luna max`, n=25): **`+0.31 [-0.26, +0.98]`**.*

| Game | Qwen M2 | DS-R2 (Lvl/Act, Trunc) | DS-R2 Tok | Luna-max (Lvl/Act, Trunc) | Luna-max Tok |
|---|---:|---:|---:|---:|---:|
| `ar25-0c556536` | 85.42 | 2.78 (1/8/28, 8/20) | 206,246 | 0.00 (0/8/11, 8/20) | 222,260 |
| `bp35-0a0ad940` | 1.18 | 0.00 (0/9/17, 11/20) | 217,241 | 0.00 (0/9/13, 7/20) | 213,453 |
| `cd82-fb555c5d` | 81.20 | 0.00 (0/6/27, 5/20) | 209,468 | 0.00 (0/6/88, 2/20) | 178,538 |
| `cn04-2fe56bfb` | 26.19 | 0.00 (0/6/16, 12/20) | 201,887 | 0.00 (0/6/15, 7/20) | 168,464 |
| `dc22-fdcac232` | 42.51 | 0.00 (0/6/16, 10/20) | 224,994 | 0.00 (0/6/11, 8/20) | 220,312 |
| `ft09-0d8bbf25` | 86.90 | 4.76 (1/6/29, 11/20) | 248,837 | 0.00 (0/6/7, 13/20) | 231,518 |
| `g50t-5849a774` | 9.25 | 0.00 (0/7/12, 13/20) | 247,409 | 0.00 (0/7/20, 7/20) | 228,903 |
| `ka59-38d34dbb` | 18.79 | 0.00 (0/7/19, 10/20) | 242,202 | 0.00 (0/7/25, 8/20) | 241,057 |
| `lf52-271a04aa` | 1.82 | 0.00 (0/10/9, 13/20) | 218,249 | 0.00 (0/10/15, 5/20) | 178,945 |
| `lp85-305b61c3` | 100.00 | 0.00 (0/8/11, 9/20) | 237,361 | 0.00 (0/8/13, 7/20) | 213,921 |
| `ls20-9607627b` | 26.88 | 0.00 (0/7/19, 12/20) | 244,189 | 1.80 (1/7/35, 4/20) | 225,656 |
| `m0r0-492f87ba` | 46.42 | 0.00 (0/6/21, 8/20) | 220,208 | 0.00 (0/6/13, 8/20) | 230,670 |
| `r11l-495a7899` | 82.14 | 0.00 (0/6/16, 8/20) | 220,635 | 0.00 (0/6/18, 7/20) | 223,960 |
| `re86-8af5384d` | 62.91 | 0.00 (0/8/5, 15/20) | 260,046 | 0.00 (0/8/24, 6/20) | 221,302 |
| `s5i5-18d95033` | 23.86 | 0.00 (0/8/30, 5/20) | 200,517 | 0.00 (0/8/13, 6/20) | 219,626 |
| `sb26-7fbdac44` | 93.23 | 0.00 (0/8/21, 6/20) | 212,362 | 2.78 (1/8/22, 4/20) | 210,398 |
| `sc25-635fd71a` | 19.60 | 0.00 (0/6/21, 7/20) | 204,598 | 0.00 (0/6/22, 5/20) | 218,116 |
| `sk48-d8078629` | 0.00 | 0.00 (0/8/5, 15/20) | 246,598 | 0.00 (0/8/13, 7/20) | 219,854 |
| `sp80-589a99af` | 13.10 | 4.76 (1/6/26, 5/20) | 180,595 | 0.00 (0/6/30, 1/15) | 122,693 |
| `su15-1944f8ab` | 27.78 | 0.00 (0/9/17, 3/20) | 181,672 | 0.00 (0/9/19, 1/20) | 174,954 |
| `tn36-ef4dde99` | 53.52 | 0.00 (0/7/61, 5/17) | 135,461 | 0.00 (0/7/13, 7/20) | 232,316 |
| `tr87-cd924810` | 92.31 | 0.00 (0/6/11, 10/20) | 224,464 | 0.00 (0/6/10, 10/20) | 237,126 |
| `tu93-0768757b` | 83.74 | 0.00 (0/9/1, 19/20) | 263,519 | 0.00 (0/9/13, 12/20) | 240,764 |
| `vc33-5430563c` | 80.36 | 0.00 (0/7/50, 2/15) | 114,218 | 0.00 (0/7/15, 5/20) | 213,227 |
| `wa30-ee6fef47` | 3.22 | 0.00 (0/9/36, 6/20) | 192,985 | 0.00 (0/9/37, 4/20) | 213,678 |
