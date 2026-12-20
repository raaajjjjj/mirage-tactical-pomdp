# Phase-1 Gate

This gate is committed before exporting map artifacts, building the environment, or running any training. Evaluation criteria, hold-out splits, seeds, and tuning budgets are locked here and must not be altered after observing evaluation results.

## 1. Held-Out Evaluation Protocol (Locked Before Training)

- **Primary metric:** Attacker round win rate across **500 held-out episodes per seed × 5 fixed evaluation seeds** (`eval_seeds = [101, 202, 303, 404, 505]`), reported as mean win rate with **95% bootstrap confidence intervals over seeds** (and paired bootstrap differences against baselines).
- **Held-out split rule — BOTH factors held out:**
  To prevent memorization of either opening timings or fixed defender angles/cadences, evaluation episodes must be drawn from configurations where **both** of the following are disjoint from training and tuning:
  1. **Spawn configurations** (`attacker_spawn_set`, `defender_spawn_set` cell pairs/tuples partitioned cleanly across `train`, `tune`, and `eval`).
  2. **Defender bot parameters** (`camper` hold cell/facing sets, `patrol-and-peek` waypoint routes, patrol speed/cadence ranges, peek durations, and reaction delay ticks partitioned into disjoint intervals/sets across `train`, `tune`, and `eval`).
- **Disjoint seed allocation:**
  - `train_seeds`: `[11, 22, 33, 44, 55]`
  - `tune_seeds`: `[1001, 1002, 1003, 1004, 1005]`
  - `eval_seeds`: `[101, 202, 303, 404, 505]` (never touched during development or hyperparameter selection)

## 2. PASS Criteria (All Required)

1. **Beats Trivial Baselines vs. Camper Bot:**
   PPO (partial-observation MLP actor, centralized critic) outperforms **both**:
   - the **Random-valid** policy, and
   - the **Shortest-Path Rush** bot
   against the **camper** bot on the held-out evaluation split, with the **95% bootstrap CI (over seeds) of the win-rate difference entirely above 0**.
2. **Information-Gathering / Exposure Discipline:**
   **Dry-peek deaths per round** (deaths caused by entering a held enemy sightline without a prior `peek` action onto that sightline) are **lower than the Shortest-Path Rush bot's** on held-out evaluation episodes.
3. **Oracle Upper Bound Reported:**
   The **oracle-observation PPO** upper bound (trained and evaluated on the identical splits and seeds with full state visibility for the actor) is run and reported alongside the partial-observation models.

## 3. Non-Gating Reported Comparisons

Reported alongside the Phase-1 Gate results (not required for PASS):
- **Architecture:** Partial-obs **MLP** actor vs. **GRU** actor.
- **Belief representation:** With vs. without **exact HMM filter** belief over the 155-cell Mirage graph (transitions derived from navmesh adjacency; no pretrained pro-demo `BeliefGRU` weights due to domain shift).
- **Scripted opponent suite:** Breakdown against both `camper` and `patrol-and-peek` defenders, plus raw environment throughput (`>= 5,000` SPS target across 16–32 vectorized environments).

## 4. Tuning Budget & Reporting Integrity

- **Fixed tuning budget:** At most **10 hyperparameter/reward-shaping configurations** may be evaluated, strictly on `tune_seeds` and the `tune` spawn/bot-parameter split.
- **No post-eval edits:** Once `eval_seeds` are run on the frozen selected checkpoint(s), **no further tuning or rule/reward edits** may be applied to that Phase-1 submission.
- **Negative results reported:** All failed gate runs, null differences, or regressions (including if HMM belief or GRU fails to help) must be documented verbatim in the final evaluation report.

## 5. Planned Execution Order

1. Commit `GATE.md` (**this milestone**).
2. Export `mirage_graph.json` (`155` cell centroids, adjacency `<= MAX_DEG`, `dist`, precomputed `vis_fov[155, MAX_DEG, 155]`, A/B site cell IDs) from `cs2-hidden-enemy-belief`.
3. Implement vectorized 2v2 environment (`move_k`, `hold_k`, `peek_k`, probabilistic duel math, 3-tick plant on A/B site, 60–80 step round clock, potential-based shaping, exact 155-cell HMM filter) + unit tests (action masking, FOV visibility, duel math) + SPS benchmark (`>= 5,000` SPS).
4. Run tuning (`<= 10` configs on `tune_seeds`), freeze configuration, run baselines + Phase-1 evaluation on `eval_seeds`, and log full results.
