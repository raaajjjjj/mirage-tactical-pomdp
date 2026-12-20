"""Exact discrete HMM filter over the 162-cell Mirage navmesh graph."""

from __future__ import annotations

import numpy as np

from mirage_pomdp.graph import MirageGraph


class ExactGraphHMM:
    """Exact Bayesian HMM belief filter over graph nodes for unseen enemies.

    Transitions are derived directly from graph adjacency:
      P(v | u) = p_stay                           if v == u
               = (1 - p_stay) / deg(u)            if v in N(u)
               = 0                                otherwise
    Observations apply exact negative evidence: any cell currently inside
    the team's FOV mask that does not contain a spotted unseen target receives
    zero likelihood, renormalizing onto the remaining consistent cells.
    """

    def __init__(self, graph: MirageGraph, p_stay: float = 0.55) -> None:
        self.graph = graph
        self.num_cells = graph.num_cells
        self.p_stay = float(p_stay)
        self.transition = self._build_transition_matrix(graph, self.p_stay)

    @staticmethod
    def _build_transition_matrix(graph: MirageGraph, p_stay: float) -> np.ndarray:
        n = graph.num_cells
        T = np.zeros((n, n), dtype=np.float32)
        for u in range(n):
            d_u = int(graph.deg[u])
            if d_u == 0:
                T[u, u] = 1.0
            else:
                T[u, u] = p_stay
                p_move = (1.0 - p_stay) / float(d_u)
                for k in range(d_u):
                    v = int(graph.neighbors[u, k])
                    T[u, v] += p_move
        return T

    def initial_belief(self, batch_size: int, prior_cells: tuple[int, ...] | None = None) -> np.ndarray:
        """Initialize belief prior [B, N] over defender side / site-holding region."""
        b = np.zeros((batch_size, self.num_cells), dtype=np.float32)
        cells = prior_cells if prior_cells else self.graph.ct_spawn_cells
        if cells:
            b[:, list(cells)] = 1.0 / float(len(cells))
        else:
            b.fill(1.0 / float(self.num_cells))
        return b

    def step(
        self,
        belief: np.ndarray,
        team_vis_mask: np.ndarray,
        spotted_enemy_cells: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance vectorized belief [B, N] by one tick and apply visibility filtering.

        Args:
            belief: Current normalized belief [B, N].
            team_vis_mask: Boolean mask [B, N] of cells currently in team FOV+LOS.
            spotted_enemy_cells: Optional int32 [B, E] cell IDs of currently visible
                enemies (-1 if unseen/dead). Cells with visible enemies are kept only if
                measuring total occupancy; for unseen-enemy tracking, visible cells are
                cleared when fewer than all alive enemies are unseen. Here we clear all
                currently visible empty cells (and if spotted_enemy_cells is given, cells
                where an enemy IS seen have likelihood 1 only if we track total mass; for
                the unseen-enemy posterior we clear all visible cells since visible enemies
                are already directly observed).
        """
        b_pred = belief @ self.transition
        # Unseen enemies cannot occupy currently visible cells where no unseen enemy hides.
        allowed = ~team_vis_mask
        b_post = b_pred * allowed.astype(np.float32)
        row_sums = b_post.sum(axis=1, keepdims=True)

        empty_rows = row_sums[:, 0] <= 1e-8
        if np.any(empty_rows):
            fallback = allowed[empty_rows].astype(np.float32)
            fb_sums = fallback.sum(axis=1, keepdims=True)
            all_vis = fb_sums[:, 0] <= 0.0
            if np.any(all_vis):
                fallback[all_vis] = 1.0 / float(self.num_cells)
                fb_sums[all_vis] = 1.0
            b_post[empty_rows] = fallback / np.maximum(fb_sums, 1e-8)
            row_sums[empty_rows] = 1.0

        return (b_post / row_sums).astype(np.float32)
