"""Loader and precomputed routing/visibility tables for mirage_graph.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MirageGraph:
    """In-memory representation of the 155-cell Mirage tactical graph."""

    map_name: str
    num_cells: int
    max_deg: int
    half_fov_deg: float
    centroids: np.ndarray        # float32 [N, 3]
    radar_coords: np.ndarray     # float32 [N, 2]
    deg: np.ndarray              # int32   [N]
    neighbors: np.ndarray        # int32   [N, MAX_DEG], -1 padded
    neighbor_valid: np.ndarray   # bool    [N, MAX_DEG]
    neighbor_dist: np.ndarray    # float32 [N, MAX_DEG]
    dist: np.ndarray             # float32 [N, N]
    vis_fov: np.ndarray          # bool    [N, MAX_DEG, N]
    vis_static: np.ndarray       # bool    [N, N]
    next_hop_k: np.ndarray       # int32   [N, N], neighbor index k to move from u toward v (-1 if u==v/unreachable)
    next_hop_cell: np.ndarray    # int32   [N, N], neighbor cell ID on shortest path (u if u==v)
    move_entry_facing: np.ndarray  # int32 [N, MAX_DEG], valid facing_k at v=neighbors[u,k] aligned with travel u->v
    site_a_cells: tuple[int, ...]
    site_b_cells: tuple[int, ...]
    site_cells: tuple[int, ...]
    is_site: np.ndarray          # bool    [N]
    t_spawn_cells: tuple[int, ...]
    ct_spawn_cells: tuple[int, ...]
    callouts: dict[str, tuple[int, ...]]
    dist_to_nearest_site: np.ndarray  # float32 [N]
    nearest_site_cell: np.ndarray     # int32   [N]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "MirageGraph":
        if path is None:
            path = Path(__file__).resolve().parents[2] / "data" / "mirage_graph.json"
        raw = json.loads(Path(path).read_text(encoding="utf-8"))

        num_cells = int(raw["num_cells"])
        max_deg = int(raw["max_deg"])
        centroids = np.asarray(raw["centroids"], dtype=np.float32)
        radar_coords = np.asarray(raw["radar_coords"], dtype=np.float32)
        deg = np.asarray(raw["deg"], dtype=np.int32)
        neighbors = np.asarray(raw["neighbors"], dtype=np.int32)
        neighbor_valid = neighbors >= 0
        neighbor_dist = np.asarray(raw["neighbor_dist"], dtype=np.float32)
        dist = np.asarray(raw["dist"], dtype=np.float32)
        vis_fov = np.asarray(raw["vis_fov"], dtype=bool)
        vis_static = np.asarray(raw["vis_static"], dtype=bool)

        site_a = tuple(int(x) for x in raw["site_a_cells"])
        site_b = tuple(int(x) for x in raw["site_b_cells"])

        # Narrow plantable cells to the tight inner bomb-plant core per site (closest to
        # site centroid with genuine sightline exposure, avoiding outer ramp/balcony edges).
        def _core_plant_cells(zone_cells: tuple[int, ...], k_core: int = 4) -> tuple[int, ...]:
            if len(zone_cells) <= k_core:
                return zone_cells
            ctr = centroids[list(zone_cells)].mean(axis=0)
            scored = []
            for c in zone_cells:
                watchers = int(
                    sum(
                        1
                        for u in range(num_cells)
                        if u != c
                        and dist[u, c] < 1200.0
                        and np.any(vis_fov[u, : deg[u], c])
                    )
                )
                if watchers >= 6:
                    d_ctr = float(np.linalg.norm(centroids[c] - ctr))
                    scored.append((d_ctr, c))
            scored.sort()
            if len(scored) >= k_core:
                return tuple(sorted(c for _, c in scored[:k_core]))
            return zone_cells

        site_a_core = _core_plant_cells(site_a, k_core=4)
        site_b_core = _core_plant_cells(site_b, k_core=4)
        site_all = tuple(sorted(set(site_a_core) | set(site_b_core)))
        is_site = np.zeros(num_cells, dtype=bool)
        if site_all:
            is_site[list(site_all)] = True

        t_spawn = tuple(int(x) for x in raw["t_spawn_cells"])
        ct_spawn = tuple(int(x) for x in raw["ct_spawn_cells"])
        callouts = {k: tuple(int(c) for c in v) for k, v in raw.get("callouts", {}).items()}

        # Precompute deterministic O(1) shortest-path next-hop lookup tables.
        next_hop_k = np.full((num_cells, num_cells), -1, dtype=np.int32)
        next_hop_cell = np.repeat(np.arange(num_cells, dtype=np.int32)[:, None], num_cells, axis=1)
        for u in range(num_cells):
            d_u = deg[u]
            if d_u == 0:
                continue
            nbrs = neighbors[u, :d_u]
            weights = neighbor_dist[u, :d_u]
            for v in range(num_cells):
                if u == v or not np.isfinite(dist[u, v]):
                    continue
                cand_costs = weights + dist[nbrs, v]
                best_k = int(np.argmin(cand_costs))
                next_hop_k[u, v] = best_k
                next_hop_cell[u, v] = int(nbrs[best_k])

        if site_all:
            site_dists = dist[:, list(site_all)]
            nearest_idx = np.argmin(site_dists, axis=1)
            dist_to_nearest_site = site_dists[np.arange(num_cells), nearest_idx].astype(np.float32)
            nearest_site_cell = np.asarray(site_all, dtype=np.int32)[nearest_idx]
        else:
            dist_to_nearest_site = np.zeros(num_cells, dtype=np.float32)
            nearest_site_cell = np.arange(num_cells, dtype=np.int32)

        # Precompute move_entry_facing[u, k]: best forward-facing neighbor index k' after stepping u -> v.
        move_entry_facing = np.zeros((num_cells, max_deg), dtype=np.int32)
        for u in range(num_cells):
            d_u = int(deg[u])
            for k in range(d_u):
                v = int(neighbors[u, k])
                d_v = int(deg[v])
                if d_v <= 1:
                    move_entry_facing[u, k] = 0
                    continue
                fwd = centroids[v, :2] - centroids[u, :2]
                fwd_norm = float(np.linalg.norm(fwd))
                if fwd_norm < 1e-5:
                    move_entry_facing[u, k] = 0
                    continue
                fwd /= fwd_norm
                v_nbrs = neighbors[v, :d_v]
                v_vecs = centroids[v_nbrs, :2] - centroids[v, :2]
                v_norms = np.maximum(np.linalg.norm(v_vecs, axis=1, keepdims=True), 1e-5)
                cosines = (v_vecs / v_norms) @ fwd
                move_entry_facing[u, k] = int(np.argmax(cosines))

        return cls(
            map_name=str(raw["map_name"]),
            num_cells=num_cells,
            max_deg=max_deg,
            half_fov_deg=float(raw["half_fov_deg"]),
            centroids=centroids,
            radar_coords=radar_coords,
            deg=deg,
            neighbors=neighbors,
            neighbor_valid=neighbor_valid,
            neighbor_dist=neighbor_dist,
            dist=dist,
            vis_fov=vis_fov,
            vis_static=vis_static,
            next_hop_k=next_hop_k,
            next_hop_cell=next_hop_cell,
            move_entry_facing=move_entry_facing,
            site_a_cells=site_a,
            site_b_cells=site_b,
            site_cells=site_all,
            is_site=is_site,
            t_spawn_cells=t_spawn,
            ct_spawn_cells=ct_spawn,
            callouts=callouts,
            dist_to_nearest_site=dist_to_nearest_site,
            nearest_site_cell=nearest_site_cell,
        )

    def find_facing_k(self, u: int, target_cell: int) -> int:
        """Return the neighbor index k at cell u whose direction best aligns toward target_cell."""
        d_u = int(self.deg[u])
        if d_u == 0:
            return 0
        if u == target_cell:
            return 0
        nbrs = self.neighbors[u, :d_u]
        matches = np.where(nbrs == target_cell)[0]
        if len(matches) > 0:
            return int(matches[0])
        vec_t = self.centroids[target_cell, :2] - self.centroids[u, :2]
        norm_t = float(np.linalg.norm(vec_t))
        if norm_t < 1e-5:
            return 0
        vec_t /= norm_t
        nbr_vecs = self.centroids[nbrs, :2] - self.centroids[u, :2]
        nbr_norms = np.maximum(np.linalg.norm(nbr_vecs, axis=1, keepdims=True), 1e-5)
        cosines = (nbr_vecs / nbr_norms) @ vec_t
        return int(np.argmax(cosines))
