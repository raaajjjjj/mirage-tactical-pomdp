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

## Scope & Commands
- **Graph & Visibility:** `data/mirage_graph.json` with `162` navmesh centroids, bounded-degree adjacency (`<= 12`), pairwise distances, precomputed `vis_fov[162, 12, 162]`, and A/B site cell IDs.
- **Agents:** 2 learned parameter-shared Attackers vs. 2 scripted Defenders (`camper`, `patrol-and-peek`; plus held-out `aggressive_rusher` robustness bot) with masked discrete actions (`move_k`, `hold_k`, `peek_k`).
- **Belief Baseline:** Exact discrete HMM filter over the 162-cell graph (no pretrained pro-demo `BeliefGRU`, avoiding domain shift).
- **Pre-registered Evaluation:** See [`GATE.md`](GATE.md) and [`ENV_SPEC.md`](ENV_SPEC.md).

```powershell
pytest -v
python scripts/calibrate_baselines.py
python scripts/train_ppo.py --mode tune --timesteps 350000 --workers 6
python scripts/train_ppo.py --mode gate --timesteps 350000 --workers 6
python scripts/plot_gate_results.py
```
