# Environment Specification (`env-v0.1.0`)

Frozen tactical mechanics and rule-anchored parameters for the offline 2v2 Mirage cell-graph POMDP. All multipliers below are derived from first-principles tactical FPS rules (prior to freezing `env-v0.1.0` and before any PPO training).

## 1. World & Sightlines
- **Graph:** `data/mirage_graph.json` (`162` connected `de_mirage` navmesh cells clustered at `280` Hammer units from `awpy-data 2000955`; `MAX_DEG = 12`).
- **FOV visibility:** `vis_fov[162, 12, 162]` precomputed via BVH occlusion (`de_mirage.mesh`, eye `+64u`, probe `+48u`) intersected with a `90°` horizontal FOV cone (`±45°`) aligned to discrete neighbor index `facing_k`.
- **Objective:** Attackers win (`+1.0`) by keeping at least one alive attacker on a core plant cell (`4` central sightline-exposed cells per site A/B) for `plant_ticks = 3` consecutive ticks. Attackers lose (`-1.0`) if both die or `max_steps = 72` ticks expire. Potential-based shaping (`coef = 0.08`, `gamma = 0.99`) rewards progress toward site without per-kill rewards.

## 2. Masked Actions (`3 * MAX_DEG`)
- `move_k`: transition `u -> v = neighbors[u, k]`, `facing = move_entry_facing[u, k]`, `mode = MOVING`. If `v` is inside a `HOLDING`/`PEEKING` defender's `vis_fov` and was not cleared by a prior `peek_k` within `peek_memory_ticks = 6`, marks a `dry_entry`.
- `hold_k`: stay at `u`, face `k`, `mode = HOLDING` (clears `dry_entry`).
- `peek_k`: stay at cover cell `u`, face `k`, `mode = PEEKING`, shoulder-check `vis_fov[u, k] | vis_fov[v, move_entry_facing[u, k]]`, and clear `v` + its forward cone in `atk_peeked_cells` for `6` ticks.

## 3. Rule-Anchored Duel Multipliers (`DuelParams`)
Each parameter reflects a qualitative tactical asymmetry rather than an arbitrary curve-fit:
- `base_damage = 52.0`, `base_hit_prob = 0.90`: baseline medium-range rifle exchange gives a **2-tick time-to-kill** (`~55` dmg/hit vs `100` HP).
- **Stance accuracy (`holding_acc_mult = 1.25 > peeking_acc_mult = 0.95 > moving_acc_mult = 0.20`):** stationary pre-aimed rifles are maximally accurate; brief shoulder-peeks incur minor counter-strafe scatter; sprinting while shooting suffers severe run-and-gun inaccuracy.
- **First-sight advantage (`first_spot_dmg_mult = 1.45`):** an observer who already had `vis_fov` on the target on the previous tick (or holds an angle as a moving target enters) initiates fire first.
- **Dry-peek vulnerability (`dry_entry_vuln_mult = 1.85`):** walking `MOVING` into an un-peeked held crosshair exposes full hitbox speed/surprise to the angle holder (`1`-tick punishment at medium range).
- **Peek exposure reduction (`peek_exposure_mult = 0.34`):** `PEEKING` exposes only a shoulder/sliver from cover (`u`), preventing reliable 1-tick deaths while gathering sightline information.
- **Range falloff (`max_duel_range = 3200.0`, `min_dist_mult = 0.45`):** linear Hammer-unit distance attenuation ensures close choke fights are decisive while cross-map spam has realistic floor attenuation.
- **Reaction acquisition (`1 / (1 + 0.18 * reaction_delay)` on tick 1 of contact):** encodes bot reaction time cleanly at ~1s/tick without muting stationary defenders across multiple cells.
