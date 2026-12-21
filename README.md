# mirage-tactical-pomdp

Offline 2v2 tactical POMDP built on the 162-cell `de_mirage` connected navmesh graph (`cluster_radius=280`, `awpy-data 2000955`) and BVH+FOV visibility logic from [`cs2-hidden-enemy-belief`](https://github.com/raaajjjjj/cs2-hidden-enemy-belief), designed for controlled partial-observability RL and exact HMM belief baselines (not Valorant, not a live game).

**Status:** **Phase-1 Gate PASSED** on frozen `env-v0.1.0` (`commit 431e413b`, 5 training seeds × 500 held-out eval episodes across 20 held-out `eval_configs` with two-axis seed × config bootstrap CIs).

## Phase-1 Gate Results (`env-v0.1.0`, 350k Timesteps, `H=256`)

Pre-registered criteria in [`GATE.md`](GATE.md) evaluated once on `eval_seeds=[101, 202, 303, 404, 505]` with Tune #3 (`lr=4e-4`, `ent_coef=0.015`, `hidden_dim=256`, stochastic POMDP rollout):

### 1. Held-Out Attacker Win Rate vs. Scripted & Oracle Baselines

| Agent / Policy | vs. Camper `[95% CI]` | Interp / Extrap | Gen Gap (`Train − Eval`) | Dry-Peek Deaths/Rd (`Camper`) | vs. Patrol `[95% CI]` | vs. Aggressive Rusher (Unseen) `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|
| `Random-Valid` | `0.36%` `[0.04, 0.84]` | — | — | `0.051` | `0.96%` `[0.40, 1.68]` | `1.40%` `[0.68, 2.28]` |
| `Shortest-Path Rush` | `6.56%` `[2.88, 11.52]` | — | — | `1.624` | `45.04%` `[25.84, 64.96]` | `78.44%` `[60.56, 93.36]` |
| `PPO-MLP (No HMM)` | `56.64%` `[38.92, 73.40]` | `61.20% / 52.08%` | `+40.66%` | `0.788` | `79.12%` `[67.80, 88.48]` | `42.80%` `[25.12, 61.17]` |
| `PPO-GRU (HMM)` | `59.24%` `[40.92, 75.84]` | `65.68% / 52.80%` | `+37.17%` | `0.790` | `76.84%` `[64.64, 86.68]` | `46.84%` `[29.84, 64.24]` |
| **`PPO-MLP (HMM)`** | **`60.32%`** `[44.07, 75.36]` | `69.60% / 51.04%` | `+31.01%` | **`0.702`** | **`78.64%`** `[68.04, 87.48]` | **`53.36%`** `[34.44, 70.44]` |
| `Good Scripted Ceiling` | `70.60%` `[54.88, 84.05]` | — | — | `0.000` | `84.16%` `[69.68, 95.08]` | `80.72%` `[66.00, 93.12]` |
| **`PPO-Oracle (Upper Bound)`** | **`76.44%`** `[65.28, 86.72]` | `80.24% / 72.64%` | `+20.09%` | **`0.475`** | **`85.92%`** `[76.56, 93.20]` | `53.76%` `[35.12, 72.88]` |

### 2. GATE.md Pass Checks & Honest Negative Findings
- **PASS — Beats Baselines vs. Camper (`95% CI > 0`):** `PPO-MLP (HMM)` beats `Random-Valid` (`+59.96%`, CI `[+43.44, +75.12]`) and `Shortest-Path Rush` (`+53.76%`, CI `[+37.04, +69.44]`).
- **PASS — Dry-Peek Exposure Discipline:** `PPO-MLP (HMM)` cuts dry-peek deaths per round against campers by `56.8%` (`0.702` vs. `1.624` for `Shortest-Path Rush`) and against patrols to `0.386` (vs. `1.056`).
- **PASS — Information Sanity Check:** `PPO-Oracle` achieves `76.44%` vs. `camper` (`+16.12` pts over `PPO-MLP (HMM)`) and `85.92%` vs. `patrol_and_peek` (`+7.28` pts), confirming partial observability imposes a real information bottleneck.
- **HMM vs. No-HMM & GRU Ablations (Nuanced / Negative Results):** Exact graph HMM beliefs reduce `train − eval` overfitting (`+31.01%` vs. `+40.66%` on `camper`) and improve held-out robustness against unseen `aggressive_rusher` bots (`53.36%` vs. `42.80%`), while tying `No-HMM` against `patrol_and_peek` (`78.64%` vs. `79.12%`). `PPO-GRU (HMM)` (`59.24%` camper / `76.84%` patrol) did not outperform the decayed-recency MLP within 350k timesteps.
- **Unseen Archetype Weakness:** Against `aggressive_rusher` bots excluded from training, all cautious PPO policies trail `Shortest-Path Rush` (`53.36%` vs. `78.44%`, diff `[-47.68, -4.68]`), because fast direct rushes surprise defenders before staging holds set up.

![Phase-1 Gate Results](outputs/phase1_gate_results.png)

## Stage 2A — In-Sim Learned Belief vs. Exact 162-Cell Graph HMM (`env-v0.1.0`)

Trained strictly inside synthetic `train_configs` rollouts (`1,600` mixed episodes; `31,393` valid unseen-defender ticks) with the `hmm_belief` slot stripped (`extract_belief_inputs`, verified zero-leakage invariant via `tests/test_belief.py`) and evaluated strictly on **unseen living defenders** (`~team_vis`) across `eval_configs` × `5 EVAL_SEEDS`:

| Model | Camper NLL `[95% CI]` (ECE / Top-5) | Patrol NLL `[95% CI]` (ECE / Top-5) | Aggressive Rusher (Unseen) `[95% CI]` | CPU B=32 SPS |
|---|---|---|---|---:|
| `UniformUnseen` | `5.0375` `[5.034, 5.040]` (`0.00000` / `4.8%`) | `5.0355` `[5.032, 5.039]` (`0.00000` / `1.1%`) | **`5.0411`** `[5.038, 5.044]` (`0.00000` / `5.4%`) | — |
| `ExactGraphHMM (Smoothed, eps=0.01)` | `4.1567` `[4.021, 4.301]` (`0.00204` / `10.3%`) | `4.2476` `[4.156, 4.341]` (`0.00093` / `19.1%`) | `6.0748` `[5.779, 6.264]` (`0.00662` / `7.9%`) | — |
| `InSimBeliefMLP` (3 seeds) | `4.4496` `[4.168, 4.747]` (`0.00123` / `8.3%`) | `4.4502` `[4.243, 4.654]` (`0.00278` / **`35.4%`**) | `5.8675` `[5.745, 5.919]` (`0.00740` / `6.4%`) | `65,273` |
| `InSimBeliefGRU` (3 seeds) | `4.4432` `[4.165, 4.736]` (`0.00124` / `8.4%`) | `4.4294` `[4.237, 4.625]` (`0.00277` / `33.3%`) | `5.8668` `[5.740, 5.920]` (`0.00733` / `6.7%`) | `30,653` |
| **`ResidualGraphBelief` (HMM + Net)** | **`4.1256`** `[3.911, 4.359]` (`0.00113` / **`26.3%`**) | **`4.2117`** `[4.063, 4.367]` (`0.00149` / `22.4%`) | `6.4981` `[6.161, 6.705]` (`0.00805` / `11.1%`) | **`71,720`** |

- **Honest Takeaways (Why Not Run a 40-min RL Re-Gate Yet):**
  - Pure standalone `InSimBeliefMLP/GRU` memorized the `24` training configurations (`train_nll ~3.62`, `gen_gap ~+0.84`), statistically losing to `ExactGraphHMM` on unseen Camper NLL (`dHMM = +0.305` / `+0.298` nats) even while lifting Patrol `Top-5 Hit` (`19.1% -> 35.4%`).
  - Anchoring learned corrections atop the exact Markov filter (`ResidualGraphBelief`) achieved the best point NLL (`4.1256` Camper, `4.2117` Patrol) and boosted Camper `Top-5 Hit` (`10.3% -> 26.3%`), with 95% two-axis CIs vs. HMM spanning zero (`dHMM = -0.0293 [-0.135, +0.076]` Camper, `-0.0375 [-0.136, +0.063]` Patrol).
  - **OOD Distribution-Shift Failure:** Against unseen `aggressive_rusher` defenders leaving CT/site priors toward T-spawn, every site-anchored model scored worse than `UniformUnseen` (`5.0411` vs. `5.87–6.50`), motivating **Step 2 (`env-v0.2.0` post-plant retake + diverse self-play)** before re-gating PPO with a learned belief filter.

![Stage 2A Belief Comparison](outputs/belief_comparison.png)

## Phase-2 Symmetric Post-Plant & Anchored League (`env-v0.2.0`, `400k` Timesteps)

Pre-registered rules and evaluation protocol in [`ENV_SPEC_v0.2.md`](ENV_SPEC_v0.2.md) and [`GATE_PHASE2.md`](GATE_PHASE2.md), calibrated on `calib_configs` (`fuse_ticks=10`, `defuse_ticks=6`, simultaneous stepping, `18/18` `±20%` sensitivity cells strictly ordered) and frozen/tagged as [`env-v0.2.0`](https://github.com/raaajjjjj/mirage-tactical-pomdp/releases/tag/env-v0.2.0) before training. Evaluated on `20` held-out `eval_configs` × `5` seeds × `500` eps:

| Attacker \ Defender | Camper `[95% CI]` | Patrol & Peek `[95% CI]` | `PPO-Def Gen1` `[95% CI]` | Aggr. Rusher (OOD) `[95% CI]` |
|---|---:|---:|---:|---:|
| `Random-Valid` | `0.4%` `[0.0, 0.8]` | `0.9%` `[0.3, 1.6]` | `0.4%` `[0.1, 0.8]` | `1.4%` `[0.6, 2.4]` |
| `Shortest-Path Rush` | `3.4%` `[1.0, 6.2]` | `60.4%` `[40.5, 80.0]` | `18.0%` `[10.3, 26.6]` | `85.4%` `[70.6, 99.7]` |
| `PPO-Atk Gen0` | `56.6%` `[41.0, 71.6]` | `86.2%` `[79.0, 92.5]` | `47.0%` `[37.0, 57.0]` | `64.1%` `[52.2, 76.5]` |
| **`PPO-Atk Gen2 (League)`** | **`73.7%`** `[60.3, 87.2]` | **`89.7%`** `[82.8, 94.6]` | **`91.9%`** `[84.4, 97.8]` | `63.6%` `[48.7, 77.3]` |
| `Good Scripted` | `73.2%` `[56.8, 87.7]` | `78.6%` `[62.5, 92.2]` | `81.2%` `[68.4, 91.4]` | `87.6%` `[75.4, 97.5]` |
| `PPO-Oracle (Upper)` | `63.9%` `[46.3, 79.6]` | `85.6%` `[78.0, 91.5]` | `58.6%` `[40.8, 75.8]` | `73.6%` `[56.1, 89.0]` |

- **What Worked (League Attacker PASS):** Anchored self-play (`PPO-Atk Gen2`) improved held-out attacker WR across all training/eval defenders — beating `Random-Valid` (`+73.28%`), `Shortest-Path Rush` (`+70.32%`) vs. `camper`, cutting dry-peek deaths by `67.8%` (`0.443` vs. `1.374` / round), cutting `train − eval` camper overfitting from `+39.0%` (`Gen 0`) to `+24.0%`, and lifting WR against `PPO-Def Gen1` from `47.0%` (`Gen 0`) to `91.9%` (`+44.88%` `[+33.96, +57.00]`).
- **Honest Negative Result (`Phase-2 Gate PASS: False`):** `PPO-Def Gen1` crushed `PPO-Atk Gen0` (`53.0%` Def WR vs. `13.8%` `patrol_and_peek`, `+39.20%` `[+27.56, +50.04]`) and held `Shortest-Path Rush` to `18.0%` plant/win rate, **but failed to beat scripted defenders against `Good Scripted`** (`18.8%` vs. `26.8%` `camper`, diff `-8.08% [-20.12, +0.76]`, and `21.4%` `patrol`, diff `-2.64% [-21.44, +15.48]`). Across all matchups, `PPO-Def Gen1` had `0%` post-plant defuse completions (`def|pl = 0%`, vs. `61%` scripted `camper` retake vs. `Rush`), winning solely by denying pre-plant entries rather than completing 6 consecutive contiguous `MODE_HOLDING` ticks on the bomb, and then got exploited back to `91.9%` by `PPO-Atk Gen2`. Both `Gen 0` and `Gen 2` also remained below `Shortest-Path Rush` against held-out OOD `aggressive_rusher` (`63.6%` vs. `85.4%`).

![Phase-2 League Results](outputs/phase2_league_results.png)

## Scope & Commands
- **Graph & Visibility:** `data/mirage_graph.json` with `162` navmesh centroids, bounded-degree adjacency (`<= 12`), pairwise distances, precomputed `vis_fov[162, 12, 162]`, and A/B site cell IDs.
- **Agents:** 2 learned parameter-shared Attackers vs. 2 scripted Defenders (`camper`, `patrol-and-peek`; plus held-out `aggressive_rusher` robustness bot) with masked discrete actions (`move_k`, `hold_k`, `peek_k`).
- **Belief Baseline:** Exact discrete HMM filter over the 162-cell graph (no pretrained pro-demo `BeliefGRU`, avoiding domain shift).
- **Pre-registered Evaluation:** See [`GATE.md`](GATE.md), [`ENV_SPEC.md`](ENV_SPEC.md), [`GATE_PHASE2.md`](GATE_PHASE2.md), and [`ENV_SPEC_v0.2.md`](ENV_SPEC_v0.2.md).

```powershell
pytest -v
python scripts/calibrate_baselines.py
python scripts/train_ppo.py --mode tune --timesteps 350000 --workers 6
python scripts/train_ppo.py --mode gate --timesteps 350000 --workers 6
python scripts/plot_gate_results.py
python scripts/train_and_eval_belief.py
python scripts/calibrate_v2.py
python scripts/train_phase2_league.py --mode tune --timesteps 350000 --workers 6
python scripts/train_phase2_league.py --mode league --timesteps 400000 --workers 5
python scripts/plot_phase2_league.py
```
