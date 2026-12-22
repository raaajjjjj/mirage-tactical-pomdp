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

## Phase-2 Symmetric Post-Plant & Anchored League (`env-v0.2.1`, `380k` Base / `192k` Retake Pre-Drill)

Pre-registered rules and evaluation protocol in [`ENV_SPEC_v0.2.md`](ENV_SPEC_v0.2.md) and [`GATE_PHASE2.md`](GATE_PHASE2.md), calibrated on `calib_configs` (`fuse_ticks=16`, `defuse_ticks=5`, Valorant-style halfway defuse checkpoint, simultaneous stepping, `18/18` `±20%` sensitivity cells strictly ordered) and frozen/tagged as [`env-v0.2.1`](https://github.com/raaajjjjj/mirage-tactical-pomdp/releases/tag/env-v0.2.1) before training (`v0.2.0` at `fuse=10, defuse=6` had collapsed to `0%` post-plant defuses vs. `Good Scripted`). Evaluated on `20` held-out `eval_configs` × `5` seeds × `500` eps (`Tune #1`: `lr=3e-4`, `ent_coef=0.012`, `def_gamma=0.999`):

| Attacker \ Defender | Camper `[95% CI]` | Patrol & Peek `[95% CI]` | `PPO-Def Gen1` `[95% CI]` | `PPO-Def Gen3` `[95% CI]` | Aggr. Rusher (OOD) `[95% CI]` |
|---|---:|---:|---:|---:|---:|
| `Random-Valid` | `0.1%` `[0.0, 0.4]` | `0.4%` `[0.0, 1.0]` | `0.3%` `[0.0, 0.8]` | `0.0%` `[0.0, 0.2]` | `0.6%` `[0.1, 1.4]` |
| `Shortest-Path Rush` | `3.5%` `[1.2, 6.2]` | `44.0%` `[25.8, 62.2]` | `8.9%` `[2.7, 17.0]` | `6.5%` `[2.8, 11.7]` | `76.4%` `[58.4, 92.1]` |
| `PPO-Atk Gen0` | `51.0%` `[35.5, 66.1]` | `72.7%` `[60.8, 83.6]` | `26.3%` `[11.9, 42.6]` | `21.2%` `[8.8, 36.6]` | `60.2%` `[46.6, 73.6]` |
| **`PPO-Atk Gen2 (League)`** | **`79.0%`** `[64.4, 91.6]` | **`92.5%`** `[86.4, 97.1]` | **`98.3%`** `[95.8, 99.6]` | **`81.8%`** `[56.8, 98.1]` | `57.7%` `[43.6, 71.7]` |
| `Good Scripted` | `62.8%` `[46.4, 78.4]` | `65.2%` `[49.3, 79.9]` | `56.4%` `[41.4, 73.0]` | **`53.7%`** `[39.2, 69.6]` | `71.0%` `[54.4, 86.4]` |
| `PPO-Oracle (Upper)` | `54.3%` `[36.0, 70.6]` | `73.7%` `[61.1, 83.6]` | `46.8%` `[24.4, 68.8]` | `41.0%` `[19.0, 62.8]` | `68.6%` `[54.7, 80.5]` |

- **What Worked:**
  - **League Attacker (PASS):** `PPO-Atk Gen2` outperformed `Random-Valid` (`+78.84%`, CI `[+64.12%, +91.24%]`) and `Shortest-Path Rush` (`+75.48%`, CI `[+60.76%, +87.80%]`) vs. `camper`, cut dry-peek deaths by `82.4%` (`0.245` vs. `1.390` / round), reduced `train − eval` camper gen gap (`+38.3%` `Gen 0` → `+18.4%` `Gen 2`), and topped `PPO-Oracle` (`79.0%` vs. `54.3%` camper; `92.5%` vs. `73.7%` patrol).
  - **Retake Curriculum + PFSP `PPO-Def Gen3`:** Adding the `192k` post-plant retake pre-drill and `def_gamma = 0.999` lifted post-plant defusal completion (`def|pl`) from `0%` (`v0.2.0`) to **`63.0%`** vs. `Rush`, **`10.6%`** vs. `Good Scripted`, **`25%`** vs. `PPO-Atk Gen0`, and **`8.7%`** vs. `PPO-Atk Gen2`. `PPO-Def Gen3` beat both `camper` and `patrol_and_peek` against `PPO-Atk Gen0` (`78.8%` Def WR vs. `49.0%` / `27.3%`; diff `+29.76%` `[+14.72%, +45.44%]` and `+51.52%` `[+31.04%, +67.92%]`) and held `Good Scripted` lower than both (`53.7%` Atk WR vs. `62.8%` `camper` / `65.2%` `patrol`).
- **Honest Negative Results (`Phase-2 Gate PASS: False`):** Although `PPO-Def Gen3` beat both `camper` (`+9.08%`) and `patrol_and_peek` (`+11.52%`) in point win rate against `Good Scripted`, its 20-config two-axis 95% CIs still spanned zero (`[-8.24%, +25.72%]` and `[-7.45%, +28.32%]`), so the strict non-zero CI criterion in `GATE_PHASE2.md` was not met. Both `PPO-Atk Gen0` (`60.2%`) and `Gen 2` (`57.7%`) also trailed `Shortest-Path Rush` (`76.4%`) against held-out OOD `aggressive_rusher` defenders.

![Phase-2 League Results](outputs/phase2_league_results.png)

**Interactive Tactical Radar (`index.html`):** Open [`index.html`](index.html) in any browser (zero dependencies) for a 162-cell Mirage POMDP replay & belief heatmap viewer (`ExactGraphHMM` vs. `ResidualGraphBelief`, `team_vis_mask` fog, Cheating Oracle toggle, timeline scrubber, schema-validated `Loaded Sim Log` JSON upload, and `Interactive Sandbox` local JS bot). Its embedded 29-tick `Demo Replay` illustrates one `env-v0.2.1` A-site peek/plant/retake round rather than summarizing the Phase-2 `PASS: False` aggregate.

**Tracked Results & Reproducibility Audit:** All evaluation JSON reports (`outputs/phase2_league_report.json`, `outputs/PHASE2_SUMMARY.md`, `outputs/phase2_league_results.png`, `outputs/tune_v2_results.json`, `outputs/calibration_v2.json`, `outputs/phase1_gate_report.json`, `outputs/belief_eval_report.json`), disjoint config pools (`configs/*.json`), and `data/mirage_graph.json` are tracked directly in git (`HEAD` commit `e74adf3` / updated here), whereas `checkpoints/*.pt` weights remain `.gitignore`d locally. Reviewers can verify the `env-v0.2.1` numbers directly from `outputs/phase2_league_report.json` (`python scripts/plot_phase2_league.py`) or re-run the full training + held-out evaluation pipeline from scratch via `python scripts/train_phase2_league.py --mode league --timesteps 380000 --workers 5`.

## Method Framing, Limitations & Paper Alignment (MAPPO / SMACv2)

Positioned against **Yu et al. ([MAPPO](https://arxiv.org/abs/2103.01955))** and **Ellis et al., NeurIPS 2023 ([SMACv2](https://arxiv.org/abs/2212.07489))**, with exact code-level distinctions verified:

| Method / Design Choice | Alignment & Scope Caveat | Failure Mode Prevented |
|---|---|---|
| **Asymmetric / Privileged-Critic CTDE** ([`ppo.py`](src/mirage_pomdp/ppo.py)) | Team-level `oracle_obs` critic (`EP`-style shared privileged state outputting one team scalar; no PopArt value normalization; dead agents masked out of `pg_loss` and `ent_loss` via `alive_m`, rather than SMAC MAPPO's `0_a` per-agent critic input replacement). `PPO-Oracle` is kept strictly as a non-deployable upper bound. Two-agent `IPPO` vs. `MAPPO` critic ablation has not been run (Yu et al., p. 6 report comparable 2-agent performance on Hanabi). | Conflating privileged training state with deployable POMDP gains; dead-agent actor gradient corruption. |
| **Static-Topology Pre-Softmax Masking** ([`ppo.py`](src/mirage_pomdp/ppo.py), [`env_v2.py`](src/mirage_pomdp/env_v2.py)) | Applies `logits.masked_fill(~action_mask, -1e9)` before `Categorical` (`Mask Before Softmax: True`, SMACv2 Table 5), with `dead_action_mask[MODE_HOLDING * max_deg] = True` guaranteeing `>= 1` valid bit. `cell_action_mask` reflects **only static graph topology** (`deg[u]` neighbors) and never leaks enemy range/presence (unlike SMACv2 Section 6.1 EPO attack masks). | Invalid-move sample waste, `NaN` entropies on dead slots, and opponent leakage through action masks. |
| **Empirical Dense Shaping** ([`env_v2.py`](src/mirage_pomdp/env_v2.py), [`train_phase2_league.py`](scripts/train_phase2_league.py)) | `env_v2.py` computes dense distance/progress shaping (`shaping_coef = 0.08`) using `gamma = 0.99` and switches the target distance map on `bomb_planted` (`dist_to_nearest_site` → `dist[planted_cell]`), while defenders train with `def_gamma = 0.999` — treated as an empirical shaping heuristic rather than Ng-invariant. | Discount-delay hiding bias (`-0.99^16 > -0.99^4`) during losing retakes and phantom penalties on plant ticks. |
| **Model-Conditional Bayes Filter** ([`hmm.py`](src/mirage_pomdp/hmm.py), [`belief_net.py`](src/mirage_pomdp/belief_net.py)) | `ExactGraphHMM` is exact only under assumed `p_stay = 0.55` uniform-neighbor transitions and `vis_fov`; `ResidualGraphBelief` applies masked logit scaling/shifting prior to `temperature` and `log_softmax`. | Overclaiming Bayes-optimality under opponent policy shift (e.g., OOD `aggressive_rusher` mismatch) or `NaN` gradients on `team_vis`. |
| **Anchored League Best-Response** ([`train_phase2_league.py`](scripts/train_phase2_league.py)) | Alternating best-response (`atk_gen0` → `def_pretrain`/`def_gen1` → `atk_gen2` → `def_gen3`) against scripted anchors + recent checkpoints (anchored PSRO-style, not uniform-history FSP). | Post-plant cold-start collapse and single-generation over-exploitation between attacker and defender policies. |
| **4-Way Disjoint Pools & OOD Hold-Out** ([`configs.py`](src/mirage_pomdp/configs.py), [`calibrate_baselines.py`](scripts/calibrate_baselines.py)) | Disjoint spawn pairs, camper anchors, patrol loops, and interp/extrap timings with two-axis `seed × config` bootstrap CIs and isolated `aggressive_rusher`; single `162`-cell Mirage graph (individual staging cell IDs and `camper`/`patrol` archetypes recur across splits). | Open-loop / layout memorization (SMACv2 Sections 5–6) and hidden inflation of aggregate CIs by OOD scenarios. |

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
python scripts/train_phase2_league.py --mode tune --timesteps 260000 --workers 6
python scripts/train_phase2_league.py --mode league --timesteps 380000 --workers 5
python scripts/plot_phase2_league.py
```
