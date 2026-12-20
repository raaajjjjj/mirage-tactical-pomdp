# Phase-1 Gate

This gate is committed before exporting map artifacts, building the environment, or running any training. Evaluation criteria, hold-out splits, seeds, configuration pools, and tuning budgets are locked here and must not be altered after observing evaluation results.

## 1. Held-Out Configuration & Seed Protocol (Locked Before Training)

- **Hold out configurations, not just seeds:**
  Seeds control stochasticity (duel rolls, random ties), while **configurations** define the tactical problem instance:
  - Attacker and defender spawn pairs (`attacker_spawn_set`, `defender_spawn_set`)
  - Defender `camper` cell and facing pairs
  - Defender `patrol-and-peek` waypoint routes, speeds/cadences, peek durations, and reaction delay ticks
  Configurations are drawn from the same generator family and partitioned into **fixed pools committed to the repo before training**:
  - **Train pool:** `>= 20` configurations (`configs/train_configs.json`)
  - **Tune pool:** `>= 10` configurations (`configs/tune_configs.json`)
  - **Held-out Eval pool:** `>= 10` configurations (`configs/eval_configs.json`), **with interpolation and extrapolation subsets explicitly tagged**:
    - **Interpolation eval configs:** held-out reaction delays strictly inside the training range (plus unseen spawn/bot combinations).
    - **Extrapolation eval configs:** held-out reaction delays strictly outside the training range (e.g., faster defender reaction ticks than seen in training), **reported separately** from interpolation.
- **Disjoint seed allocation:**
  - `train_seeds`: `[11, 22, 33, 44, 55]`
  - `tune_seeds`: `[1001, 1002, 1003, 1004, 1005]`
  - `eval_seeds`: `[101, 202, 303, 404, 505]` (never touched during development or hyperparameter selection)
- **Primary metric & two-axis resampling:**
  Attacker round win rate across **500 held-out episodes per seed × 5 fixed evaluation seeds** (`eval_seeds`).
  Bootstrap confidence intervals (**95% CI**) must **resample BOTH sources of variance** (evaluation seeds AND held-out evaluation configurations — e.g. two-way / hierarchical cluster bootstrap over seeds and eval configs), never seeds alone.
- **Generalization gap:**
  Report `train_win_rate - eval_win_rate` (train config pool vs. held-out eval config pool, matched by seed count) directly to quantify configuration memorization.

## 2. Pre-Training Environment Calibration Gate (Required Before Any PPO Run)

Before training any PPO agent, run and record baseline calibrations on the fixed config pools:
- **Baselines & ceiling:**
  1. `Random-valid` policy
  2. `Shortest-Path Rush` bot
  3. Hand-coded `Good Scripted Attacker` (uses `peek_k` on held sightlines / contested corners and holds/trades toward site — serves as a behavioral ceiling)
- **Calibration target:**
  `Shortest-Path Rush` should achieve roughly **15–35% attacker win rate against the `camper` bot** (far below an 80% trivial-win regime and clearly above a 0% broken/impossible regime), with `Random-valid < Shortest-Path Rush < Good Scripted Attacker`.
- **Information sanity check (after PPO training starts):**
  Verify that **oracle-observation PPO** beats **partial-observation PPO**, confirming that hidden-information partial observability materially affects performance in this environment.

## 3. Phase-1 PASS Criteria (All Required)

1. **Beats Trivial Baselines vs. Camper Bot:**
   PPO (partial-observation MLP actor, centralized critic) outperforms **both**:
   - `Random-valid`, and
   - `Shortest-Path Rush`
   against the `camper` bot on the held-out evaluation pool, with the **95% bootstrap CI (resampling both seeds and eval configs) of the win-rate difference entirely above 0**.
2. **Information-Gathering / Exposure Discipline:**
   **Dry-peek deaths per round** (deaths caused by entering a held enemy sightline without a prior `peek` action onto that sightline) are **lower than the `Shortest-Path Rush` bot's** on held-out evaluation episodes.
3. **Oracle Upper Bound Reported:**
   The **oracle-observation PPO** upper bound (trained and evaluated on the identical config pools and seeds with full state visibility for the actor) is run and reported alongside partial-observation models.

## 4. Non-Gating Reported Comparisons & Robustness

Reported alongside the Phase-1 Gate results (not required for PASS):
- **Interpolation vs. Extrapolation split:** Separate held-out win rates and CIs for unseen reaction delays inside vs. outside the training range.
- **Generalization gap:** `train_configs` win rate minus `eval_configs` win rate.
- **Unseen archetype robustness test:** Evaluation against **one defender archetype excluded from training**, such as an `aggressive_rusher` bot.
- **Architecture:** Partial-obs **MLP** actor vs. **GRU** actor.
- **Belief representation:** With vs. without **exact HMM filter** belief over the 162-cell Mirage graph (transitions derived from navmesh adjacency; no pretrained pro-demo `BeliefGRU` weights due to domain shift).
- **Throughput:** Vectorized raw environment throughput (`>= 5,000` SPS target across 16–32 environments).

## 5. Tuning Budget & Reporting Integrity

- **Fixed tuning budget:** At most **10 hyperparameter/reward-shaping configurations** may be evaluated, strictly on `tune_seeds` and `tune_configs`.
- **No post-eval edits:** Once `eval_seeds` are run on the frozen selected checkpoint(s), **no further tuning or rule/reward edits** may be applied to that Phase-1 submission.
- **Negative results reported:** All failed gate runs, null differences, calibration misses, or regressions (including if HMM belief or GRU fails to help) must be documented verbatim.

## 6. Execution Order

1. Commit strengthened `GATE.md` (**this milestone**).
2. Export `mirage_graph.json` (`162` connected walkable centroids from `de_mirage.nav`, adjacency `<= MAX_DEG=12`, `dist`, precomputed `vis_fov[162, 12, 162]`, A/B site cell IDs).
3. Implement vectorized 2v2 environment, fixed `configs/{train,tune,eval}_configs.json`, and unit tests (`action masking`, `FOV visibility`, `duel math`) + SPS benchmark (`>= 5,000` SPS).
4. Implement `Random-valid`, `Shortest-Path Rush`, and `Good Scripted Attacker` + `camper`, `patrol-and-peek`, and `aggressive_rusher` defender bots; calibrate until `Shortest-Path Rush` sits around ~15–35% vs. `camper`, and record baseline win rates before starting PPO training.
