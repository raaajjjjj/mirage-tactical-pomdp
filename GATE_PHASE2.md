# Phase-2 Gate (`env-v0.2.0`)

Locked before implementing/calibrating `env-v0.2.0` training runs. All criteria use the same 4-way disjoint config pools (`train_configs`, `tune_configs`, `calib_configs`, `eval_configs`) and fixed seeds (`TRAIN_SEEDS`, `TUNE_SEEDS`, `EVAL_SEEDS`).

## 1. Pre-Training `env-v0.2.0` Calibration Gate (Strictly on `calib_configs`)
Before running any v0.2 PPO or self-play:
1. Run `Random-valid`, `Shortest-Path Rush`, `Good Scripted Attacker`, and `Oracle Scripted Attacker` against scripted `camper` and `patrol_and_peek` (both equipped with post-plant retake/defuse logic).
2. Confirm **post-plant retakes actually matter**: at least a non-trivial fraction (`>= 10%`) of completed plants vs. retaking defenders result in successful **defuses** against `Shortest-Path Rush` / `Good Scripted` (proving `v0.2.0` has not collapsed into "plant = instant win").
3. Confirm ordering `Random-valid < Shortest-Path Rush < Good Scripted < Oracle Scripted` holds across a `±20%` sensitivity sweep on `fuse_ticks` and `defuse_ticks` without stalemate/clock exploits.
4. Freeze and tag `env-v0.2.0` before training.

## 2. Phase-2 PASS Criteria (`5 seeds × 500 held-out eval episodes`)
Evaluated on `eval_cfgs` (`20` configs: `10 interp`, `10 extrap`) × `EVAL_SEEDS` with two-axis seed × config 95% bootstrap CIs:
1. **Attacker PPO Beats Baselines (`v0.2.0`):** Anchored self-play `PPO_Atk (HMM)` beats `Random-valid` and `Shortest-Path Rush` against scripted `camper` (`95%` CI of difference strictly `> 0`) with lower dry-peek deaths/rd than `Shortest-Path Rush`.
2. **Defender PPO Beats Scripted Campers/Patrols:** Anchored self-play `PPO_Def (HMM)` achieves higher defender win rate (lower attacker win rate) against held-out `Good Scripted Attacker` and frozen Phase-2 Attacker PPO baselines than scripted `camper` / `patrol_and_peek` on `eval_configs` (`95%` CI reported).
3. **Round-Robin League Progression & Generalization:** Report full cross-play win matrix across generation checkpoints (`Gen 0 scripted/Phase-1`, `Gen 1`, `Gen 2`), `train − eval` generalization gap, `interp` vs. `extrap` split, and held-out `aggressive_rusher` robustness (keeping `aggressive_rusher` strictly excluded from training!).

## 3. Discipline
- At most `10` tuning configurations strictly on `tune_configs`.
- Zero edits to `env_v2.py` or `ENV_SPEC_v0.2.md` after starting training.
- Negative results reported verbatim (including if self-play still loses to `aggressive_rusher` or overfits to training generations).
