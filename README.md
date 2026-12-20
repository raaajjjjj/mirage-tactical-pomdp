# mirage-tactical-pomdp

Offline 2v2 tactical POMDP built on the 162-cell `de_mirage` connected navmesh graph (`cluster_radius=280`, `awpy-data 2000955`) and BVH+FOV visibility logic from [`cs2-hidden-enemy-belief`](https://github.com/raaajjjjj/cs2-hidden-enemy-belief), designed for controlled partial-observability RL and exact HMM belief baselines (not Valorant, not a live game).

**Status:** Phase-1 Gate locked (`GATE.md`), `mirage_graph.json` exported (`162` cells, `MAX_DEG=12`).

## Scope (v0)
- **Graph & Visibility:** `data/mirage_graph.json` with `162` navmesh centroids, bounded-degree adjacency (`<= 12`), pairwise distances, precomputed `vis_fov[162, 12, 162]`, and A/B site cell IDs.
- **Agents:** 2 learned parameter-shared Attackers vs. 2 scripted Defenders (`camper`, `patrol-and-peek`; plus held-out `aggressive_rusher` robustness bot) with masked discrete actions (`move_k`, `hold_k`, `peek_k`).
- **Belief Baseline:** Exact discrete HMM filter over the 162-cell graph (no pretrained pro-demo `BeliefGRU`, avoiding domain shift).
- **Pre-registered Evaluation:** See [`GATE.md`](GATE.md).
