# mirage-tactical-pomdp

Offline 2v2 tactical POMDP built on the 155-cell `de_mirage` navmesh graph and FOV visibility logic from [`cs2-hidden-enemy-belief`](https://github.com/raaajjjjj/cs2-hidden-enemy-belief), designed for controlled partial-observability RL and exact HMM belief baselines (not Valorant, not a live game).

**Status:** Phase-1 Gate locked (`GATE.md` committed prior to map export, environment implementation, or training).

## Planned Scope (v0)
- **Graph & Visibility:** `mirage_graph.json` with 155 navmesh centroids, bounded-degree adjacency (`<= MAX_DEG`), pairwise distances, precomputed `vis_fov[155, MAX_DEG, 155]`, and A/B site cell IDs.
- **Agents:** 2 learned parameter-shared Attackers vs. 2 scripted Defenders (`camper`, `patrol-and-peek`) with masked discrete actions (`move_k`, `hold_k`, `peek_k`).
- **Belief Baseline:** Exact discrete HMM filter over the 155-cell graph (no pretrained pro-demo `BeliefGRU`, avoiding domain shift).
- **Pre-registered Evaluation:** See [`GATE.md`](GATE.md).
