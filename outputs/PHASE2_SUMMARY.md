# Phase-2 League Evaluation Report (`env-v0.2.0`)

- **Env Version:** `v0.2.0` (`fuse_ticks=10`, `defuse_ticks=6`, simultaneous stepping)
- **Git Commit:** `f480cf1b`
- **Phase-2 Gate PASS:** `False`

## Round-Robin Cross-Play Matrix (Held-Out `eval_configs` × 5 Seeds × 500 Eps)

| Attacker \ Defender | Camper | Patrol &
Peek | PPO-Def
Gen1 | Aggr. Rusher
(OOD) |
|---|---|---|---|---|
| Random-Valid | **0.4%** `[0.0, 0.8]` (pl 1%, def|pl 33%) | **0.9%** `[0.3, 1.6]` (pl 1%, def|pl 26%) | **0.4%** `[0.1, 0.8]` (pl 0%, def|pl 0%) | **1.4%** `[0.6, 2.4]` (pl 2%, def|pl 5%) |
| Shortest Rush | **3.4%** `[1.0, 6.2]` (pl 9%, def|pl 61%) | **60.4%** `[40.5, 80.0]` (pl 82%, def|pl 26%) | **18.0%** `[10.3, 26.6]` (pl 18%, def|pl 0%) | **85.4%** `[70.6, 99.7]` (pl 86%, def|pl 0%) |
| PPO-Atk Gen0 | **56.6%** `[41.0, 71.6]` (pl 62%, def|pl 8%) | **86.2%** `[79.0, 92.5]` (pl 93%, def|pl 7%) | **47.0%** `[37.0, 57.0]` (pl 47%, def|pl 0%) | **64.1%** `[52.2, 76.5]` (pl 64%, def|pl 0%) |
| PPO-Atk Gen2 (League) | **73.7%** `[60.3, 87.2]` (pl 79%, def|pl 7%) | **89.7%** `[82.8, 94.6]` (pl 96%, def|pl 7%) | **91.9%** `[84.4, 97.8]` (pl 92%, def|pl 0%) | **63.6%** `[48.7, 77.3]` (pl 64%, def|pl 0%) |
| Good Scripted | **73.2%** `[56.8, 87.7]` (pl 73%, def|pl 0%) | **78.6%** `[62.5, 92.2]` (pl 86%, def|pl 8%) | **81.2%** `[68.4, 91.4]` (pl 81%, def|pl 0%) | **87.6%** `[75.4, 97.5]` (pl 88%, def|pl 0%) |
| PPO-Oracle (Upper) | **63.9%** `[46.3, 79.6]` (pl 66%, def|pl 3%) | **85.6%** `[78.0, 91.5]` (pl 93%, def|pl 8%) | **58.6%** `[40.8, 75.8]` (pl 59%, def|pl 0%) | **73.6%** `[56.1, 89.0]` (pl 74%, def|pl 0%) |

## Key Generalization, Interp vs Extrap & Gate Differences

- `atk_gen2_beats_random_camper_ci`: **+73.28%** `[+59.96%, +86.96%]`
- `atk_gen2_beats_rush_camper_ci`: **+70.32%** `[+56.24%, +84.36%]`
- `atk_gen2_lower_dry_than_rush`: `True`
- `def_gen1_vs_camper_against_good_ci`: **-8.08%** `[-20.12%, +0.76%]`
- `def_gen1_vs_patrol_against_good_ci`: **-2.64%** `[-21.44%, +15.48%]`
- `def_gen1_vs_camper_against_gen0_ci`: **+9.60%** `[-3.40%, +23.48%]`
- `def_gen1_vs_patrol_against_gen0_ci`: **+39.20%** `[+27.56%, +50.04%]`
- `gen2_vs_gen0_against_def_gen1_ci`: **+44.88%** `[+33.96%, +57.00%]`

## Attacker PPO Diagnostics (`eval_configs` vs `train_configs`)

- `ppo_atk_gen0` vs `camper` (Camper): Eval **56.64%** (Interp 65.0%, Extrap 48.3%), Train 95.6%, GenGap +39.0%, Dry/rd 0.592, Peeks/rd 10.54
- `ppo_atk_gen0` vs `patrol_and_peek` (Patrol &
Peek): Eval **86.24%** (Interp 87.0%, Extrap 85.4%), Train 92.2%, GenGap +6.0%, Dry/rd 0.098, Peeks/rd 14.42
- `ppo_atk_gen0` vs `ppo_def_gen1` (PPO-Def
Gen1): Eval **47.04%** (Interp 49.1%, Extrap 45.0%), Train 57.5%, GenGap +10.4%, Dry/rd 0.608, Peeks/rd 9.01
- `ppo_atk_gen0` vs `aggressive_rusher` (Aggr. Rusher
(OOD)): Eval **64.08%** (Interp 58.2%, Extrap 70.0%), Train 70.8%, GenGap +6.7%, Dry/rd 0.523, Peeks/rd 10.35
- `ppo_atk_gen2` vs `camper` (Camper): Eval **73.68%** (Interp 76.4%, Extrap 71.0%), Train 97.7%, GenGap +24.0%, Dry/rd 0.443, Peeks/rd 12.50
- `ppo_atk_gen2` vs `patrol_and_peek` (Patrol &
Peek): Eval **89.68%** (Interp 90.4%, Extrap 89.0%), Train 92.6%, GenGap +2.9%, Dry/rd 0.094, Peeks/rd 14.25
- `ppo_atk_gen2` vs `ppo_def_gen1` (PPO-Def
Gen1): Eval **91.92%** (Interp 90.8%, Extrap 93.0%), Train 97.8%, GenGap +5.8%, Dry/rd 0.124, Peeks/rd 14.77
- `ppo_atk_gen2` vs `aggressive_rusher` (Aggr. Rusher
(OOD)): Eval **63.60%** (Interp 58.1%, Extrap 69.1%), Train 74.5%, GenGap +10.9%, Dry/rd 0.523, Peeks/rd 9.98
- `ppo_oracle` vs `camper` (Camper): Eval **63.92%** (Interp 71.0%, Extrap 56.8%), Train 97.5%, GenGap +33.6%, Dry/rd 0.609, Peeks/rd 16.21
- `ppo_oracle` vs `patrol_and_peek` (Patrol &
Peek): Eval **85.64%** (Interp 88.5%, Extrap 82.8%), Train 90.3%, GenGap +4.7%, Dry/rd 0.107, Peeks/rd 18.87
- `ppo_oracle` vs `ppo_def_gen1` (PPO-Def
Gen1): Eval **58.56%** (Interp 61.2%, Extrap 55.9%), Train 65.7%, GenGap +7.1%, Dry/rd 0.643, Peeks/rd 14.75
- `ppo_oracle` vs `aggressive_rusher` (Aggr. Rusher
(OOD)): Eval **73.56%** (Interp 69.3%, Extrap 77.8%), Train 77.7%, GenGap +4.2%, Dry/rd 0.340, Peeks/rd 15.59
