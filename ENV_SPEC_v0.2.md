# Environment Specification (`env-v0.2.0`)

Pre-registered rules for the symmetric post-plant Mirage 2v2 POMDP (`MirageTacticalEnvV2`). Keeps `env-v0.1.0` (`src/mirage_pomdp/env.py`, `ENV_SPEC.md`, `GATE.md`) untouched as the Phase-1 reference baseline.

## 1. Key Additions Over `env-v0.1.0`
1. **Simultaneous Turn Execution (`step(atk_actions, def_actions=None)`):**
   - Pre-step visibility and held sightlines (`held_atk_mask`, `held_def_mask`) are frozen **before** moving either side, eliminating the v0.1.0 attacker-first movement order bias.
   - If `def_actions is None`, scripted defenders (`camper`, `patrol_and_peek`, `aggressive_rusher` + post-plant retake AI) compute actions from pre-step state/visibility.
   - Both sides share symmetric `3 * MAX_DEG = 36` masked actions (`move_k`, `hold_k`, `peek_k`) and symmetric `dry_entry` tracking (`def_dry_entry` mirrors `atk_dry_entry`).
2. **Post-Plant Retake & Defuse Loop (`fuse_ticks = 10`, `defuse_ticks = 6`):**
   - **Pre-plant (`!bomb_planted`):** Identical site plant condition (`plant_ticks = 3` consecutive ticks on core A/B site cells). If `all_atk_dead` or `step_count >= max_steps (72)` occurs before plant, defenders win (`atk: -1, def: +1`). If `all_def_dead` pre-plant, round continues until plant or `max_steps` (unless attackers already stand on site and complete `plant_ticks`).
   - **Plant trigger:** Locks `bomb_planted = True`, `planted_cell = core_site_cell`, initializes `bomb_fuse_left = 10`, and announces the bomb cell (updating `def_hmm` belief around `planted_cell` + neighbors).
   - **Why `fuse_ticks = 10, defuse_ticks = 6`:** Measured directly on `mirage_graph.json`, `CT -> site` averages `6.7` graph hops (`2..11`) while `A <-> B` rotations span `7..16` hops (`mean 10.8`). Setting `defuse_ticks = 6` (`2×` `plant_ticks = 3`) and `fuse_ticks = 10` creates a tight `4`-tick travel window (`10 - 6 = 4`) so CT/mid-anchored or fast-rotating defenders can retake and defuse (`defuse|plant ≈ 30–38%` against Rush) while deep passive anchors must rotate on early info or lose to detonation — giving learned defenders a concrete positioning & rotation skill gap over static campers.
   - **Post-plant resolution:**
     - `max_steps = 72` round clock **pauses** once planted; only `bomb_fuse_left` decrements.
     - `all_atk_dead` does **not** terminate a planted round: defenders must still physically reach `planted_cell` and stay alive in `MODE_HOLDING` on `planted_cell` for `defuse_ticks = 6` consecutive ticks (moving off `planted_cell` or `MODE_PEEKING` resets `def_defuse_ticks = 0`; taking damage does not pause unless killed).
     - `all_def_dead` post-plant ends immediately in **Attacker win** (`atk: +1, def: -1`).
     - `def_defuse_ticks >= 6` ends in **Defender win** (`atk: -1, def: +1`); `bomb_fuse_left <= 0` ends in **Attacker win** (`atk: +1, def: -1`).
3. **Symmetric Team Observations (`obs_dim = 18 + 4*12 + 9 + 18 + 3*162 = 579`):**
   - `own_block (18)`: `own_pos(3), own_fvec(2), own_mode_oh(3), hp(1), alive(1), dist_target(1), on_target(1), step_frac(1), plant_frac(1), role_is_def(1), bomb_planted(1), fuse_frac(1), defuse_frac(1)`.
   - `dist_target` and `nbr_target_delta`: for attackers pre-plant = nearest site (`dist_to_nearest_site`), post-plant = `dist[:, planted_cell]`; for defenders pre-plant = nearest site (`dist_to_nearest_site`), post-plant = `dist[:, planted_cell]`.
   - Separate zero-leakage `atk_hmm` (unseen defenders) and `def_hmm` (unseen attackers), plus team-private `atk_last_seen` / `def_last_seen` and `atk_peeked_cells` / `def_peeked_cells` so neither team reads opponent private memory or sightlines.
4. **Potential-Based Shaping:**
   - Pre-plant: identical attacker site potential (`shaping_coef = 0.08`, zeroed on terminal); defender pre-plant shaping = `0.0` (avoids pulling campers/patrols off angles pre-plant).
   - Post-plant: attacker potential frozen at `1.15` (no spurious incentive to flee vs trade); defender shaping shifts cleanly relative to initial post-plant distance baseline toward `planted_cell` + defuse progress (`shaping_coef = 0.08`, anchored to `0` on the plant transition tick so planting creates zero phantom defender penalty).

## 2. Duel Multipliers (`DuelParams`)
Unchanged from `env-v0.1.0` (`base_damage=52.0`, `base_hit_prob=0.90`, `holding=1.25`, `peeking=0.95`, `moving=0.20`, `first_spot=1.45`, `dry_entry=1.85`, `peek_exposure=0.34`, `max_duel_range=3200.0`, `min_dist_mult=0.45`).
