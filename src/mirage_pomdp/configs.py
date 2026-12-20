"""Configuration pools and train/tune/eval hold-out partitioning for Mirage 2v2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from mirage_pomdp.graph import MirageGraph


@dataclass(frozen=True)
class ScenarioConfig:
    """Single tactical round configuration (spawn + defender bot parameters)."""

    config_id: str
    split: str                  # "train" | "tune" | "eval_interp" | "eval_extrap"
    attacker_spawns: tuple[int, int]
    defender_spawns: tuple[int, int]
    camper_facings: tuple[int, int]
    patrol_routes: tuple[tuple[int, ...], tuple[int, ...]]
    patrol_interval: int        # ticks between patrol hops
    peek_duration: int          # ticks spent peeking/holding at patrol waypoints
    reaction_delay: int         # ticks before defender fires after initial contact


def _find_attacker_staging_cells(graph: MirageGraph, min_site_dist: float = 1950.0) -> list[int]:
    """Collect T-side spawn/staging cells far enough from sites to cross contested chokes."""
    candidates = set(graph.t_spawn_cells)
    for name in ("SideAlley", "BackAlley", "PalaceAlley"):
        candidates.update(graph.callouts.get(name, ()))
    valid = [
        int(c)
        for c in sorted(candidates)
        if graph.dist_to_nearest_site[c] >= min_site_dist and graph.deg[c] >= 1
    ]
    return valid


def _find_site_approach_cells(
    graph: MirageGraph, staging: list[int], site_key: str
) -> set[int]:
    """Collect all cells along shortest paths from staging cells to a target site."""
    site_list = graph.site_a_cells if site_key == "A" else graph.site_b_cells
    path_cells: set[int] = set(site_list)
    for s in staging:
        tgt = min(site_list, key=lambda x: float(graph.dist[s, x]))
        cur = s
        steps = 0
        while cur != tgt and steps < 40:
            cur = int(graph.next_hop_cell[cur, tgt])
            path_cells.add(cur)
            steps += 1
    return path_cells


def _find_site_camper_anchors(
    graph: MirageGraph,
    approach_cells: set[int],
    staging_set: set[int],
) -> list[tuple[int, int]]:
    """Find (cell, facing_k) defense anchors covering actual site/approach cells."""
    anchors: list[tuple[int, int]] = []
    for u in range(graph.num_cells):
        if u in staging_set or graph.dist_to_nearest_site[u] > 1400.0:
            continue
        d_u = int(graph.deg[u])
        for k in range(d_u):
            vis = set(np.where(graph.vis_fov[u, k])[0]) - {u}
            if len(vis & approach_cells) >= 2:
                anchors.append((int(u), int(k)))
    return anchors


def _build_patrol_routes(
    graph: MirageGraph,
    anchors: list[tuple[int, int]],
    route_len: int = 3,
) -> list[tuple[int, ...]]:
    """Build deterministic short patrol waypoint loops starting from valid defense cells."""
    seen_routes: set[tuple[int, ...]] = set()
    routes: list[tuple[int, ...]] = []
    anchor_cells = sorted({u for u, _ in anchors})
    t_set = set(graph.t_spawn_cells)

    for start in anchor_cells:
        d_start = int(graph.deg[start])
        for k1 in range(d_start):
            mid = int(graph.neighbors[start, k1])
            if mid in t_set or graph.dist_to_nearest_site[mid] > 900.0:
                continue
            d_mid = int(graph.deg[mid])
            for k2 in range(d_mid):
                end = int(graph.neighbors[mid, k2])
                if end == start or end == mid or end in t_set or graph.dist_to_nearest_site[end] > 900.0:
                    continue
                route = (start, mid, end) if route_len == 3 else (start, mid)
                # Canonicalize by sorted tuple key to prevent duplicate reversed loops in different splits
                canon = tuple(sorted(route))
                if canon not in seen_routes:
                    seen_routes.add(canon)
                    routes.append(route)
    return routes


def generate_config_pools(
    graph: MirageGraph,
    seed: int = 20261220,
    n_train: int = 24,
    n_tune: int = 12,
    n_calib: int = 12,
    n_eval_interp: int = 10,
    n_eval_extrap: int = 10,
) -> dict[str, list[ScenarioConfig]]:
    """Generate and deterministically partition disjoint train/tune/calib/eval pools.

    All four pools use strictly disjoint attacker spawn pairs, camper (cell, facing)
    anchors, and patrol waypoint loops:
      - train:       reaction_delay in {1, 3}
      - tune:        reaction_delay in {1, 3}
      - calib:       reaction_delay in {1, 3} (used strictly for env calibration)
      - eval_interp: reaction_delay == 2 (strictly inside [1, 3])
      - eval_extrap: reaction_delay == 0 (strictly faster/outside [1, 3])
    """
    rng = np.random.default_rng(seed)

    staging = _find_attacker_staging_cells(graph)
    staging_set = set(staging)
    spawn_pairs = [
        (staging[i], staging[j])
        for i in range(len(staging))
        for j in range(i + 1, len(staging))
    ]
    rng.shuffle(spawn_pairs)

    a_approach = _find_site_approach_cells(graph, staging, "A")
    b_approach = _find_site_approach_cells(graph, staging, "B")
    a_anchors = _find_site_camper_anchors(graph, a_approach, staging_set)
    b_anchors = _find_site_camper_anchors(graph, b_approach, staging_set)
    rng.shuffle(a_anchors)
    rng.shuffle(b_anchors)

    a_routes = _build_patrol_routes(graph, a_anchors)
    b_routes = _build_patrol_routes(graph, b_anchors)
    rng.shuffle(a_routes)
    rng.shuffle(b_routes)

    def _split_list(
        items: list,
        f_train: float = 0.42,
        f_tune: float = 0.18,
        f_calib: float = 0.18,
    ):
        n = len(items)
        i1 = max(1, int(round(n * f_train)))
        i2 = max(i1 + 1, int(round(n * (f_train + f_tune))))
        i3 = max(i2 + 1, int(round(n * (f_train + f_tune + f_calib))))
        return items[:i1], items[i1:i2], items[i2:i3], items[i3:]

    sp_tr, sp_tu, sp_ca, sp_ev = _split_list(spawn_pairs)
    aa_tr, aa_tu, aa_ca, aa_ev = _split_list(a_anchors)
    ba_tr, ba_tu, ba_ca, ba_ev = _split_list(b_anchors)
    ar_tr, ar_tu, ar_ca, ar_ev = _split_list(a_routes)
    br_tr, br_tu, br_ca, br_ev = _split_list(b_routes)

    # Assign each unique anchor / canonical route globally to its first split owner so
    # an overlapping connector/mid anchor never leaks across train/tune/calib/eval.
    split_aa = [("train", aa_tr), ("tune", aa_tu), ("calib", aa_ca), ("eval", aa_ev)]
    owner_anchor: dict[tuple[int, int], str] = {}
    for sname, pool in split_aa:
        for item in pool:
            owner_anchor.setdefault(item, sname)
    ba_tr = [x for x in ba_tr if owner_anchor.get(x, "train") == "train"] or ba_tr
    ba_tu = [x for x in ba_tu if owner_anchor.get(x, "tune") == "tune"] or ba_tu
    ba_ca = [x for x in ba_ca if owner_anchor.get(x, "calib") == "calib"] or ba_ca
    ba_ev = [x for x in ba_ev if owner_anchor.get(x, "eval") == "eval"] or ba_ev

    split_ar = [("train", ar_tr), ("tune", ar_tu), ("calib", ar_ca), ("eval", ar_ev)]
    owner_route: dict[tuple[int, ...], str] = {}
    for sname, pool in split_ar:
        for item in pool:
            owner_route.setdefault(tuple(sorted(item)), sname)
    br_tr = [x for x in br_tr if owner_route.get(tuple(sorted(x)), "train") == "train"] or br_tr
    br_tu = [x for x in br_tu if owner_route.get(tuple(sorted(x)), "tune") == "tune"] or br_tu
    br_ca = [x for x in br_ca if owner_route.get(tuple(sorted(x)), "calib") == "calib"] or br_ca
    br_ev = [x for x in br_ev if owner_route.get(tuple(sorted(x)), "eval") == "eval"] or br_ev

    # Split eval anchors/spawns cleanly between interp and extrap too if enough exist,
    # while keeping eval completely disjoint from train and tune.
    def _sample_configs(
        split_name: str,
        count: int,
        sp_pool: list[tuple[int, int]],
        aa_pool: list[tuple[int, int]],
        ba_pool: list[tuple[int, int]],
        ar_pool: list[tuple[int, ...]],
        br_pool: list[tuple[int, ...]],
        reaction_choices: list[int],
        patrol_intervals: list[int],
        peek_durations: list[int],
    ) -> list[ScenarioConfig]:
        def _rush_path(start: int) -> set[int]:
            tgt = int(graph.nearest_site_cell[start])
            p = {start, tgt}
            cur = start
            for _ in range(30):
                if cur == tgt:
                    break
                cur = int(graph.next_hop_cell[cur, tgt])
                p.add(cur)
            return p

        out: list[ScenarioConfig] = []
        for idx in range(count):
            atk_sp = sp_pool[idx % len(sp_pool)]
            if idx % 2 == 1:
                atk_sp = (atk_sp[1], atk_sp[0])
            rp = _rush_path(atk_sp[0]) | _rush_path(atk_sp[1])

            # Pick disjoint-pool anchors that guard both the target site cell and near-site approach
            tgt_a0 = int(graph.nearest_site_cell[atk_sp[0]])
            rp_near = {c for c in rp if graph.dist_to_nearest_site[c] <= 950.0}
            ca = aa_pool[int(rng.integers(0, len(aa_pool)))]
            cb = ba_pool[int(rng.integers(0, len(ba_pool)))]
            best_pair = (ca, cb)
            best_score = -1
            for _ in range(120):
                va = set(np.where(graph.vis_fov[ca[0], ca[1]])[0])
                vb = set(np.where(graph.vis_fov[cb[0], cb[1]])[0])
                v_all = va | vb
                watches_tgt = 1 if (tgt_a0 in v_all) else 0
                score = watches_tgt * 100 + len(v_all & rp_near)
                if score > best_score:
                    best_score = score
                    best_pair = (ca, cb)
                if watches_tgt and len(v_all & rp_near) >= 3:
                    break
                ca = aa_pool[int(rng.integers(0, len(aa_pool)))]
                cb = ba_pool[int(rng.integers(0, len(ba_pool)))]
            ca, cb = best_pair

            # Also pick near-site patrol routes from disjoint pools that cover the site/approach
            ra = ar_pool[int(rng.integers(0, len(ar_pool)))]
            rb = br_pool[int(rng.integers(0, len(br_pool)))]
            best_rpair = (ra, rb)
            best_rscore = -1
            for _ in range(60):
                r_vis = set()
                for cell in ra + rb:
                    r_vis.update(np.where(graph.vis_static[cell])[0])
                r_score = (100 if tgt_a0 in r_vis else 0) + len(r_vis & rp_near)
                if r_score > best_rscore:
                    best_rscore = r_score
                    best_rpair = (ra, rb)
                if tgt_a0 in r_vis and len(r_vis & rp_near) >= 3:
                    break
                ra = ar_pool[int(rng.integers(0, len(ar_pool)))]
                rb = br_pool[int(rng.integers(0, len(br_pool)))]
            ra, rb = best_rpair
            # Vary defender order (A+B vs B+A)
            if idx % 2 == 0:
                def_sp = (ca[0], cb[0])
                def_fc = (ca[1], cb[1])
                routes = (ra, rb)
            else:
                def_sp = (cb[0], ca[0])
                def_fc = (cb[1], ca[1])
                routes = (rb, ra)
            out.append(
                ScenarioConfig(
                    config_id=f"{split_name}_{idx:02d}",
                    split=split_name,
                    attacker_spawns=(int(atk_sp[0]), int(atk_sp[1])),
                    defender_spawns=(int(def_sp[0]), int(def_sp[1])),
                    camper_facings=(int(def_fc[0]), int(def_fc[1])),
                    patrol_routes=routes,
                    patrol_interval=int(patrol_intervals[idx % len(patrol_intervals)]),
                    peek_duration=int(peek_durations[idx % len(peek_durations)]),
                    reaction_delay=int(reaction_choices[idx % len(reaction_choices)]),
                )
            )
        return out

    train_cfgs = _sample_configs(
        "train", n_train, sp_tr, aa_tr, ba_tr, ar_tr, br_tr,
        reaction_choices=[1, 3],
        patrol_intervals=[3, 5],
        peek_durations=[3, 5],
    )
    tune_cfgs = _sample_configs(
        "tune", n_tune, sp_tu, aa_tu, ba_tu, ar_tu, br_tu,
        reaction_choices=[1, 3],
        patrol_intervals=[3, 5],
        peek_durations=[3, 5],
    )
    calib_cfgs = _sample_configs(
        "calib", n_calib, sp_ca, aa_ca, ba_ca, ar_ca, br_ca,
        reaction_choices=[1, 3],
        patrol_intervals=[3, 5],
        peek_durations=[3, 5],
    )
    eval_interp_cfgs = _sample_configs(
        "eval_interp", n_eval_interp, sp_ev[: len(sp_ev) // 2 or len(sp_ev)],
        aa_ev, ba_ev, ar_ev, br_ev,
        reaction_choices=[2],
        patrol_intervals=[4],
        peek_durations=[4],
    )
    eval_extrap_cfgs = _sample_configs(
        "eval_extrap", n_eval_extrap, sp_ev[len(sp_ev) // 2 :] or sp_ev,
        aa_ev, ba_ev, ar_ev, br_ev,
        reaction_choices=[0],
        patrol_intervals=[2],
        peek_durations=[2],
    )

    return {
        "train": train_cfgs,
        "tune": tune_cfgs,
        "calib": calib_cfgs,
        "eval_interp": eval_interp_cfgs,
        "eval_extrap": eval_extrap_cfgs,
        "eval": eval_interp_cfgs + eval_extrap_cfgs,
    }


def save_config_pools(pools: dict[str, list[ScenarioConfig]], out_dir: str | Path) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for key in ("train", "tune", "calib", "eval"):
        payload = [asdict(c) for c in pools[key]]
        (out_path / f"{key}_configs.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )


def load_config_pool(path: str | Path) -> list[ScenarioConfig]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: list[ScenarioConfig] = []
    for item in raw:
        out.append(
            ScenarioConfig(
                config_id=str(item["config_id"]),
                split=str(item["split"]),
                attacker_spawns=(int(item["attacker_spawns"][0]), int(item["attacker_spawns"][1])),
                defender_spawns=(int(item["defender_spawns"][0]), int(item["defender_spawns"][1])),
                camper_facings=(int(item["camper_facings"][0]), int(item["camper_facings"][1])),
                patrol_routes=(
                    tuple(int(x) for x in item["patrol_routes"][0]),
                    tuple(int(x) for x in item["patrol_routes"][1]),
                ),
                patrol_interval=int(item["patrol_interval"]),
                peek_duration=int(item["peek_duration"]),
                reaction_delay=int(item["reaction_delay"]),
            )
        )
    return out
