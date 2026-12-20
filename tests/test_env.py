"""Unit tests for Mirage 2v2 graph, action masking, FOV visibility, duel math, HMM, and splits."""

from __future__ import annotations

import numpy as np
import pytest

from mirage_pomdp.configs import generate_config_pools
from mirage_pomdp.env import (
    MODE_HOLDING,
    MODE_MOVING,
    MODE_PEEKING,
    DuelParams,
    MirageTacticalEnv,
    compute_shot_stats,
)
from mirage_pomdp.graph import MirageGraph
from mirage_pomdp.hmm import ExactGraphHMM


@pytest.fixture(scope="module")
def graph() -> MirageGraph:
    return MirageGraph.load()


@pytest.fixture(scope="module")
def pools(graph: MirageGraph):
    return generate_config_pools(graph)


def test_graph_invariants(graph: MirageGraph) -> None:
    assert graph.num_cells == 162
    assert graph.max_deg == 12
    assert graph.vis_fov.shape == (162, 12, 162)
    assert np.all(graph.deg >= 1)
    assert np.all(np.isfinite(graph.dist))
    assert len(graph.site_a_cells) > 0 and len(graph.site_b_cells) > 0
    for u in range(graph.num_cells):
        d_u = int(graph.deg[u])
        for k in range(graph.max_deg):
            if k < d_u:
                assert graph.vis_fov[u, k, u]
                assert np.all(graph.vis_fov[u, k] <= graph.vis_static[u])
            else:
                assert not np.any(graph.vis_fov[u, k])


def test_action_masking(graph: MirageGraph, pools) -> None:
    env = MirageTacticalEnv(graph, pools["train"], num_envs=4, strict_mask=True, seed=7)
    obs, _ = env.reset(seed=7)
    masks = obs["action_mask"]
    assert masks.shape == (4, 2, 3 * graph.max_deg)

    for b in range(4):
        for a in range(2):
            u = int(env.atk_cell[b, a])
            d_u = int(graph.deg[u])
            for m in range(3):
                for k in range(graph.max_deg):
                    expected = k < d_u
                    assert bool(masks[b, a, m * graph.max_deg + k]) == expected

    # Dead attacker must have only hold_0 valid
    env.atk_hp[0, 1] = 0.0
    dead_mask = env.get_action_masks()[0, 1]
    assert int(dead_mask.sum()) == 1
    assert bool(dead_mask[MODE_HOLDING * graph.max_deg])

    # Illegal masked action must raise when strict_mask=True
    bad_actions = np.full((4, 2), MODE_MOVING * graph.max_deg + (graph.max_deg - 1), dtype=np.int32)
    # Find an attacker whose deg < max_deg so last k is guaranteed invalid
    for b in range(4):
        for a in range(2):
            if graph.deg[env.atk_cell[b, a]] < graph.max_deg:
                with pytest.raises(ValueError, match="Illegal masked action"):
                    env.step(bad_actions)
                return


def test_fov_visibility_and_peek_mechanics(graph: MirageGraph, pools) -> None:
    # Find a cell u with >= 2 neighbors where facing k0 sees a cell v0 that k1 does NOT see
    found = None
    for u in range(graph.num_cells):
        if graph.deg[u] < 2:
            continue
        for k0 in range(int(graph.deg[u])):
            for k1 in range(int(graph.deg[u])):
                if k0 == k1:
                    continue
                diff = np.where(graph.vis_fov[u, k0] & (~graph.vis_fov[u, k1]))[0]
                if len(diff) > 0:
                    found = (u, k0, k1, int(diff[0]))
                    break
            if found:
                break
        if found:
            break
    assert found is not None
    u, k0, k1, def_cell = found

    env = MirageTacticalEnv(graph, pools["train"], num_envs=1, bot_archetype="camper", seed=1)
    env.reset(seed=1)
    env.atk_cell[0] = [u, u]
    env.atk_facing[0] = [k0, k1]
    env.atk_mode[0] = [MODE_HOLDING, MODE_HOLDING]
    env.atk_hp[0] = [100.0, 100.0]
    env.def_cell[0] = [def_cell, def_cell]
    env.def_hp[0] = [100.0, 0.0]

    _, _, atk_sees_def, _ = env._compute_visibility()
    assert bool(atk_sees_def[0, 0, 0])
    assert not bool(atk_sees_def[0, 1, 0])

    # Verify peek_k clears neighbor v while dry move_k into held sightline flags dry_entry
    # Pick a cell v watched by a defender facing k_d from c_d
    edge_pair = None
    for c_d in range(graph.num_cells):
        for k_d in range(int(graph.deg[c_d])):
            seen_cells = np.where(graph.vis_fov[c_d, k_d])[0]
            for v in seen_cells:
                v = int(v)
                if v == c_d:
                    continue
                for k_u in range(int(graph.deg[v])):
                    u2 = int(graph.neighbors[v, k_u])
                    if u2 == c_d:
                        continue
                    edge_pair = (c_d, k_d, u2, v)
                    break
            if edge_pair:
                break
        if edge_pair:
            break
    assert edge_pair is not None
    c_d, k_d, u2, v = edge_pair
    k_to_v = int(np.where(graph.neighbors[u2, : graph.deg[u2]] == v)[0][0])

    # Case A: Dry move into held cell v without prior peek
    env.reset(seed=2)
    env.atk_cell[0] = [u2, u2]
    env.atk_peeked_cells[0] = 0
    env.def_cell[0] = [c_d, c_d]
    env.def_facing[0] = [k_d, k_d]
    env.def_mode[0] = [MODE_HOLDING, MODE_HOLDING]
    env.def_hp[0] = [100.0, 0.0]
    env.cfg_camper_facings[env.env_cfg_idx[0], 0] = k_d
    env.step(np.array([[MODE_MOVING * graph.max_deg + k_to_v, MODE_HOLDING * graph.max_deg]]))
    assert env.atk_cell[0, 0] == v
    assert bool(env.atk_dry_entry[0, 0])

    # Case B: Peek first, then move into v -> NOT a dry entry
    env.reset(seed=2)
    env.atk_cell[0] = [u2, u2]
    env.atk_peeked_cells[0] = 0
    env.def_cell[0] = [c_d, c_d]
    env.def_facing[0] = [k_d, k_d]
    env.def_mode[0] = [MODE_HOLDING, MODE_HOLDING]
    env.def_hp[0] = [100.0, 0.0]
    env.cfg_camper_facings[env.env_cfg_idx[0], 0] = k_d
    env.step(np.array([[MODE_PEEKING * graph.max_deg + k_to_v, MODE_HOLDING * graph.max_deg]]))
    assert env.atk_peeked_cells[0, v] > 0
    env.step(np.array([[MODE_MOVING * graph.max_deg + k_to_v, MODE_HOLDING * graph.max_deg]]))
    assert env.atk_cell[0, 0] == v
    assert not bool(env.atk_dry_entry[0, 0])


def test_duel_math_modifiers() -> None:
    params = DuelParams()
    d500 = np.array([500.0], dtype=np.float32)
    d2000 = np.array([2000.0], dtype=np.float32)
    f_false = np.array([False])
    f_true = np.array([True])

    # Holding > Peeking > Moving accuracy & damage
    p_hold, d_hold = compute_shot_stats(
        np.array([MODE_HOLDING]), np.array([MODE_HOLDING]), d500, f_false, f_false, params
    )
    p_peek, d_peek = compute_shot_stats(
        np.array([MODE_PEEKING]), np.array([MODE_HOLDING]), d500, f_false, f_false, params
    )
    p_move, d_move = compute_shot_stats(
        np.array([MODE_MOVING]), np.array([MODE_HOLDING]), d500, f_false, f_false, params
    )
    assert p_hold > p_peek > p_move
    assert d_hold > d_peek > d_move
    # Medium-range holding duel yields ~2-3 tick TTK (~35-60 dmg/tick)
    assert 30.0 <= float(d_hold[0]) <= 65.0

    # Spotted first increases damage
    _, d_first = compute_shot_stats(
        np.array([MODE_HOLDING]), np.array([MODE_HOLDING]), d500, f_true, f_false, params
    )
    assert d_first > d_hold

    # Dry-entry vulnerability increases damage; peek target reduces exposure
    _, d_dry = compute_shot_stats(
        np.array([MODE_HOLDING]), np.array([MODE_MOVING]), d500, f_false, f_true, params
    )
    _, d_peeking_tgt = compute_shot_stats(
        np.array([MODE_HOLDING]), np.array([MODE_PEEKING]), d500, f_false, f_false, params
    )
    assert d_dry > d_hold > d_peeking_tgt

    # Distance attenuates both hit prob and damage
    p_far, d_far = compute_shot_stats(
        np.array([MODE_HOLDING]), np.array([MODE_HOLDING]), d2000, f_false, f_false, params
    )
    assert p_hold > p_far and d_hold > d_far


def test_hmm_belief_update(graph: MirageGraph) -> None:
    hmm = ExactGraphHMM(graph, p_stay=0.5)
    b = hmm.initial_belief(batch_size=2)
    assert np.allclose(b.sum(axis=1), 1.0, atol=1e-5)
    vis = np.zeros((2, graph.num_cells), dtype=bool)
    vis[0, graph.vis_fov[70, 0]] = True
    b_next = hmm.step(b, vis)
    assert np.allclose(b_next.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(b_next[0, vis[0]], 0.0)


def test_config_pools_strictly_disjoint(pools) -> None:
    tr, tu, ca, ev = pools["train"], pools["tune"], pools["calib"], pools["eval"]
    assert len(tr) >= 20
    assert len(tu) >= 10
    assert len(ca) >= 10
    assert len(ev) >= 10

    def _canonical_spawns(cfgs):
        return {tuple(sorted(c.attacker_spawns)) for c in cfgs}

    def _camper_anchors(cfgs):
        return {(c.defender_spawns[i], c.camper_facings[i]) for c in cfgs for i in range(2)}

    def _patrol_loops(cfgs):
        return {tuple(sorted(c.patrol_routes[i])) for c in cfgs for i in range(2)}

    split_lists = [("train", tr), ("tune", tu), ("calib", ca), ("eval", ev)]
    for i in range(len(split_lists)):
        for j in range(i + 1, len(split_lists)):
            n1, p1 = split_lists[i]
            n2, p2 = split_lists[j]
            assert _canonical_spawns(p1).isdisjoint(_canonical_spawns(p2)), f"spawns overlap {n1}/{n2}"
            assert _camper_anchors(p1).isdisjoint(_camper_anchors(p2)), f"anchors overlap {n1}/{n2}"
            assert _patrol_loops(p1).isdisjoint(_patrol_loops(p2)), f"routes overlap {n1}/{n2}"

    # Verify interpolation vs extrapolation reaction delays
    tr_delays = {c.reaction_delay for c in tr}
    interp_delays = {c.reaction_delay for c in pools["eval_interp"]}
    extrap_delays = {c.reaction_delay for c in pools["eval_extrap"]}
    assert tr_delays == {1, 3}
    assert interp_delays == {2}
    assert extrap_delays == {0}


def test_camper_approach_coverage(graph: MirageGraph, pools) -> None:
    """Verify every config's campers cover a minimum fraction of shortest-path approach cells."""
    for split_name in ("train", "tune", "calib", "eval"):
        cfgs = pools[split_name]
        coverages = []
        tgt_watched = 0
        for c in cfgs:
            tgt = int(graph.nearest_site_cell[c.attacker_spawns[0]])
            near_path: set[int] = set()
            for sp in c.attacker_spawns:
                cur = sp
                for _ in range(30):
                    if cur == tgt:
                        near_path.add(cur)
                        break
                    if graph.dist_to_nearest_site[cur] <= 950.0:
                        near_path.add(cur)
                    cur = int(graph.next_hop_cell[cur, tgt])
            v0 = graph.vis_fov[c.defender_spawns[0], c.camper_facings[0]]
            v1 = graph.vis_fov[c.defender_spawns[1], c.camper_facings[1]]
            union_vis = v0 | v1
            if union_vis[tgt]:
                tgt_watched += 1
            cov_frac = float(sum(1 for cell in near_path if union_vis[cell])) / max(len(near_path), 1)
            coverages.append(cov_frac)
        assert min(coverages) >= 0.15, f"{split_name} min coverage too low: {min(coverages):.3f}"
        assert np.mean(coverages) >= 0.30, f"{split_name} mean coverage too low: {np.mean(coverages):.3f}"
        assert tgt_watched / len(cfgs) >= 0.85, f"{split_name} target watch rate too low: {tgt_watched}/{len(cfgs)}"
