# Phase-2 League Evaluation Report (`env-v0.2.1`)

- **Env Version:** `v0.2.1` (`fuse_ticks=16`, `defuse_ticks=5`, halfway checkpoint, simultaneous stepping)
- **Git Commit:** `78f5ab6c`
- **Phase-2 Gate PASS:** `False`

## Round-Robin Cross-Play Matrix (Held-Out `eval_configs` × 5 Seeds × 500 Eps)

| Attacker \ Defender | Camper | Patrol & Peek | PPO-Def Gen1 | PPO-Def Gen3 | Aggr. Rusher (OOD) |
|---|---|---|---|---|---|
| Random-Valid | **0.1%** `[0.0, 0.4]` (pl 0%, def|pl 63%) | **0.4%** `[0.0, 1.0]` (pl 1%, def|pl 56%) | **0.3%** `[0.0, 0.8]` (pl 0%, def|pl 36%) | **0.0%** `[0.0, 0.2]` (pl 0%, def|pl 40%) | **0.6%** `[0.1, 1.4]` (pl 1%, def|pl 53%) |
| Shortest Rush | **3.5%** `[1.2, 6.2]` (pl 9%, def|pl 61%) | **44.0%** `[25.8, 62.2]` (pl 81%, def|pl 46%) | **8.9%** `[2.7, 17.0]` (pl 16%, def|pl 52%) | **6.5%** `[2.8, 11.7]` (pl 16%, def|pl 63%) | **76.4%** `[58.4, 92.1]` (pl 85%, def|pl 10%) |
| PPO-Atk Gen0 | **51.0%** `[35.5, 66.1]` (pl 63%, def|pl 19%) | **72.7%** `[60.8, 83.6]` (pl 90%, def|pl 19%) | **26.3%** `[11.9, 42.6]` (pl 29%, def|pl 8%) | **21.2%** `[8.8, 36.6]` (pl 31%, def|pl 25%) | **60.2%** `[46.6, 73.6]` (pl 64%, def|pl 6%) |
| PPO-Atk Gen2 (League) | **79.0%** `[64.4, 91.6]` (pl 85%, def|pl 7%) | **92.5%** `[86.4, 97.1]` (pl 98%, def|pl 6%) | **98.3%** `[95.8, 99.6]` (pl 98%, def|pl 0%) | **81.8%** `[56.8, 98.1]` (pl 87%, def|pl 9%) | **57.7%** `[43.6, 71.7]` (pl 64%, def|pl 9%) |
| Good Scripted | **62.8%** `[46.4, 78.4]` (pl 73%, def|pl 14%) | **65.2%** `[49.3, 79.9]` (pl 85%, def|pl 24%) | **56.4%** `[41.4, 73.0]` (pl 60%, def|pl 7%) | **53.7%** `[39.2, 69.6]` (pl 60%, def|pl 11%) | **71.0%** `[54.4, 86.4]` (pl 88%, def|pl 19%) |
| PPO-Oracle (Upper) | **54.3%** `[36.0, 70.6]` (pl 67%, def|pl 20%) | **73.7%** `[61.1, 83.6]` (pl 89%, def|pl 18%) | **46.8%** `[24.4, 68.8]` (pl 48%, def|pl 4%) | **41.0%** `[19.0, 62.8]` (pl 47%, def|pl 19%) | **68.6%** `[54.7, 80.5]` (pl 72%, def|pl 4%) |

## Key Generalization, Interp vs Extrap & Gate Differences

- `atk_gen2_beats_random_camper_ci`: **+78.84%** `[+64.12%, +91.24%]`
- `atk_gen2_beats_rush_camper_ci`: **+75.48%** `[+60.76%, +87.80%]`
- `atk_gen2_lower_dry_than_rush`: `True`
- `def_gen3_vs_camper_against_good_ci`: **+9.08%** `[-8.24%, +25.72%]`
- `def_gen3_vs_patrol_against_good_ci`: **+11.52%** `[-7.45%, +28.32%]`
- `def_gen3_vs_camper_against_gen0_ci`: **+29.76%** `[+14.72%, +45.44%]`
- `def_gen3_vs_patrol_against_gen0_ci`: **+51.52%** `[+31.04%, +67.92%]`
- `def_gen3_vs_camper_against_gen2_ci`: **-2.80%** `[-28.12%, +24.65%]`
- `def_gen3_vs_def1_against_gen2_ci`: **+16.52%** `[-0.56%, +42.24%]`
- `gen2_vs_gen0_against_def_gen1_ci`: **+71.96%** `[+55.20%, +87.24%]`

## Attacker PPO Diagnostics (`eval_configs` vs `train_configs`)

- `ppo_atk_gen0` vs `camper` (Camper): Eval **50.96%** (Interp 54.8%, Extrap 47.1%), Train 89.2%, GenGap +38.3%, Dry/rd 0.652, Peeks/rd 14.81
- `ppo_atk_gen0` vs `patrol_and_peek` (Patrol & Peek): Eval **72.72%** (Interp 71.4%, Extrap 74.0%), Train 75.0%, GenGap +2.2%, Dry/rd 0.149, Peeks/rd 19.47
- `ppo_atk_gen0` vs `ppo_def_gen1` (PPO-Def Gen1): Eval **26.32%** (Interp 25.9%, Extrap 26.7%), Train 49.3%, GenGap +23.0%, Dry/rd 0.992, Peeks/rd 10.70
- `ppo_atk_gen0` vs `ppo_def_gen3` (PPO-Def Gen3): Eval **21.20%** (Interp 22.4%, Extrap 20.0%), Train 46.8%, GenGap +25.6%, Dry/rd 0.780, Peeks/rd 11.14
- `ppo_atk_gen0` vs `aggressive_rusher` (Aggr. Rusher (OOD)): Eval **60.20%** (Interp 57.0%, Extrap 63.4%), Train 71.9%, GenGap +11.7%, Dry/rd 0.464, Peeks/rd 14.56
- `ppo_atk_gen2` vs `camper` (Camper): Eval **78.96%** (Interp 74.7%, Extrap 83.2%), Train 97.4%, GenGap +18.4%, Dry/rd 0.245, Peeks/rd 18.71
- `ppo_atk_gen2` vs `patrol_and_peek` (Patrol & Peek): Eval **92.52%** (Interp 91.9%, Extrap 93.1%), Train 90.8%, GenGap -1.7%, Dry/rd 0.047, Peeks/rd 21.00
- `ppo_atk_gen2` vs `ppo_def_gen1` (PPO-Def Gen1): Eval **98.28%** (Interp 97.9%, Extrap 98.6%), Train 98.7%, GenGap +0.5%, Dry/rd 0.040, Peeks/rd 24.09
- `ppo_atk_gen2` vs `ppo_def_gen3` (PPO-Def Gen3): Eval **81.76%** (Interp 83.4%, Extrap 80.1%), Train 87.4%, GenGap +5.7%, Dry/rd 0.065, Peeks/rd 20.04
- `ppo_atk_gen2` vs `aggressive_rusher` (Aggr. Rusher (OOD)): Eval **57.68%** (Interp 53.5%, Extrap 61.8%), Train 70.3%, GenGap +12.6%, Dry/rd 0.533, Peeks/rd 12.48
- `ppo_oracle` vs `camper` (Camper): Eval **54.32%** (Interp 55.9%, Extrap 52.7%), Train 89.3%, GenGap +35.0%, Dry/rd 0.520, Peeks/rd 14.98
- `ppo_oracle` vs `patrol_and_peek` (Patrol & Peek): Eval **73.72%** (Interp 71.7%, Extrap 75.8%), Train 79.2%, GenGap +5.4%, Dry/rd 0.091, Peeks/rd 17.68
- `ppo_oracle` vs `ppo_def_gen1` (PPO-Def Gen1): Eval **46.76%** (Interp 46.5%, Extrap 47.0%), Train 60.0%, GenGap +13.2%, Dry/rd 0.577, Peeks/rd 15.84
- `ppo_oracle` vs `ppo_def_gen3` (PPO-Def Gen3): Eval **41.00%** (Interp 42.6%, Extrap 39.4%), Train 56.7%, GenGap +15.7%, Dry/rd 0.411, Peeks/rd 15.20
- `ppo_oracle` vs `aggressive_rusher` (Aggr. Rusher (OOD)): Eval **68.64%** (Interp 66.6%, Extrap 70.7%), Train 77.3%, GenGap +8.7%, Dry/rd 0.310, Peeks/rd 13.97
