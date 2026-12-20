"""Vectorized 2v2 Mirage tactical POMDP environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mirage_pomdp.configs import ScenarioConfig
from mirage_pomdp.graph import MirageGraph
from mirage_pomdp.hmm import ExactGraphHMM

ENV_VERSION = "v0.1.0"

MODE_MOVING = 0
MODE_HOLDING = 1
MODE_PEEKING = 2


@dataclass(frozen=True)
class DuelParams:
    """Parameters governing probabilistic per-tick duel resolution."""

    base_damage: float = 52.0
    base_hit_prob: float = 0.90
    holding_acc_mult: float = 1.25
    peeking_acc_mult: float = 0.95
    moving_acc_mult: float = 0.20
    first_spot_dmg_mult: float = 1.45
    dry_entry_vuln_mult: float = 1.85
    peek_exposure_mult: float = 0.34
    max_duel_range: float = 3200.0
    min_dist_mult: float = 0.45
    dmg_jitter_low: float = 0.90
    dmg_jitter_high: float = 1.10


def compute_shot_stats(
    shooter_mode: np.ndarray,
    target_mode: np.ndarray,
    distance: np.ndarray,
    spotted_first: np.ndarray,
    target_dry_entry: np.ndarray,
    params: DuelParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized per-shot (hit_prob, expected_damage) from tactical modifiers.

    Args:
        shooter_mode: int32 array in {0=MOVING, 1=HOLDING, 2=PEEKING}.
        target_mode: int32 array in {0=MOVING, 1=HOLDING, 2=PEEKING}.
        distance: float32 Hammer distance between shooter and target cells.
        spotted_first: bool array indicating shooter spotted target before target spotted shooter.
        target_dry_entry: bool array indicating target moved into a held sightline un-peeked.
        params: DuelParams configuration.

    Returns:
        hit_prob: float32 array in [0, 1].
        expected_hit_damage: float32 damage applied when shot hits.
    """
    acc_mult = np.where(
        shooter_mode == MODE_HOLDING,
        params.holding_acc_mult,
        np.where(shooter_mode == MODE_PEEKING, params.peeking_acc_mult, params.moving_acc_mult),
    ).astype(np.float32)

    vuln_mult = np.where(
        target_mode == MODE_PEEKING,
        params.peek_exposure_mult,
        np.where(target_dry_entry, params.dry_entry_vuln_mult, 1.0),
    ).astype(np.float32)

    spot_mult = np.where(spotted_first, params.first_spot_dmg_mult, 1.0).astype(np.float32)

    dist_mult = np.clip(
        1.0 - distance / max(params.max_duel_range, 1.0),
        params.min_dist_mult,
        1.0,
    ).astype(np.float32)

    hit_prob = np.clip(params.base_hit_prob * acc_mult * dist_mult, 0.05, 0.98).astype(np.float32)
    dmg_on_hit = (params.base_damage * acc_mult * vuln_mult * spot_mult * dist_mult).astype(
        np.float32
    )
    return hit_prob, dmg_on_hit


class MirageTacticalEnv:
    """Vectorized 2v2 partial-observation environment on the 162-cell Mirage graph."""

    def __init__(
        self,
        graph: MirageGraph,
        configs: list[ScenarioConfig],
        num_envs: int = 16,
        bot_archetype: str = "camper",
        max_steps: int = 72,
        plant_ticks: int = 3,
        peek_memory_ticks: int = 6,
        last_seen_decay: float = 0.88,
        shaping_coef: float = 0.08,
        gamma: float = 0.99,
        use_hmm: bool = True,
        duel_params: DuelParams | None = None,
        auto_reset: bool = False,
        strict_mask: bool = False,
        seed: int = 0,
    ) -> None:
        if bot_archetype not in ("camper", "patrol_and_peek", "aggressive_rusher"):
            raise ValueError(f"Unsupported bot_archetype: {bot_archetype}")
        if not configs:
            raise ValueError("configs must be non-empty")

        self.graph = graph
        self.configs = configs
        self.num_envs = int(num_envs)
        self.bot_archetype = bot_archetype
        self.max_steps = int(max_steps)
        self.plant_ticks = int(plant_ticks)
        self.peek_memory_ticks = int(peek_memory_ticks)
        self.last_seen_decay = float(last_seen_decay)
        self.shaping_coef = float(shaping_coef)
        self.gamma = float(gamma)
        self.use_hmm = bool(use_hmm)
        self.duel_params = duel_params or DuelParams()
        self.auto_reset = bool(auto_reset)
        self.strict_mask = bool(strict_mask)
        self.rng = np.random.default_rng(seed)

        self.num_cells = graph.num_cells
        self.max_deg = graph.max_deg
        self.num_actions = 3 * self.max_deg
        self.hmm = ExactGraphHMM(graph, p_stay=0.55)

        # Normalize centroids into [-1, 1] scale for neural observations.
        c_min = graph.centroids.min(axis=0, keepdims=True)
        c_span = np.maximum(graph.centroids.max(axis=0, keepdims=True) - c_min, 1.0)
        self.norm_centroids = (2.0 * (graph.centroids - c_min) / c_span - 1.0).astype(np.float32)

        # Precompute unit 2D direction vector & site-watching / widest-FOV facing per cell
        self.facing_vecs = np.zeros((self.num_cells, self.max_deg, 2), dtype=np.float32)
        self.best_look_facing = np.zeros(self.num_cells, dtype=np.int32)
        site_and_adj = graph.is_site.copy()
        for sc in graph.site_cells:
            d_s = int(graph.deg[sc])
            site_and_adj[graph.neighbors[sc, :d_s]] = True
        for u in range(self.num_cells):
            d_u = int(graph.deg[u])
            best_score = -1
            for k in range(d_u):
                site_cov = int((graph.vis_fov[u, k] & site_and_adj).sum())
                tot_cov = int(graph.vis_fov[u, k].sum())
                score = site_cov * 100 + tot_cov
                if score > best_score:
                    best_score = score
                    self.best_look_facing[u] = k
                v = int(graph.neighbors[u, k])
                dv = graph.centroids[v, :2] - graph.centroids[u, :2]
                norm = float(np.linalg.norm(dv))
                if norm > 1e-5:
                    self.facing_vecs[u, k] = dv / norm

        # Precompute action mask lookup per cell [N, 3 * MAX_DEG]
        self.cell_action_mask = np.zeros((self.num_cells, self.num_actions), dtype=bool)
        for u in range(self.num_cells):
            d_u = int(graph.deg[u])
            for m in range(3):
                self.cell_action_mask[u, m * self.max_deg : m * self.max_deg + d_u] = True
        self.dead_action_mask = np.zeros(self.num_actions, dtype=bool)
        self.dead_action_mask[MODE_HOLDING * self.max_deg] = True  # valid no-op hold_0

        # Precompute packed config arrays for vectorized reset/stepping
        self.n_configs = len(configs)
        self.cfg_atk_spawns = np.array([c.attacker_spawns for c in configs], dtype=np.int32)
        self.cfg_def_spawns = np.array([c.defender_spawns for c in configs], dtype=np.int32)
        self.cfg_camper_facings = np.array([c.camper_facings for c in configs], dtype=np.int32)
        self.cfg_patrol_interval = np.array([c.patrol_interval for c in configs], dtype=np.int32)
        self.cfg_peek_duration = np.array([c.peek_duration for c in configs], dtype=np.int32)
        self.cfg_reaction_delay = np.array([c.reaction_delay for c in configs], dtype=np.int32)
        max_route = max(max(len(r) for r in c.patrol_routes) for c in configs)
        self.cfg_patrol_routes = np.full((self.n_configs, 2, max_route), -1, dtype=np.int32)
        self.cfg_patrol_lens = np.zeros((self.n_configs, 2), dtype=np.int32)
        for i, c in enumerate(configs):
            for d in range(2):
                r = c.patrol_routes[d]
                self.cfg_patrol_lens[i, d] = len(r)
                self.cfg_patrol_routes[i, d, : len(r)] = r

        # Defender initial belief prior region: union of non-T defense cells near sites
        def_prior = sorted(
            {
                c
                for cfg in configs
                for c in cfg.defender_spawns
            }
            | set(graph.site_a_cells)
            | set(graph.site_b_cells)
            | set(graph.ct_spawn_cells)
        )
        self.def_prior_cells = tuple(def_prior)

        # Allocate runtime state buffers
        B = self.num_envs
        N = self.num_cells
        self.env_cfg_idx = np.zeros(B, dtype=np.int32)
        self.atk_cell = np.zeros((B, 2), dtype=np.int32)
        self.atk_facing = np.zeros((B, 2), dtype=np.int32)
        self.atk_mode = np.zeros((B, 2), dtype=np.int32)
        self.atk_hp = np.zeros((B, 2), dtype=np.float32)

        self.def_cell = np.zeros((B, 2), dtype=np.int32)
        self.def_facing = np.zeros((B, 2), dtype=np.int32)
        self.def_mode = np.zeros((B, 2), dtype=np.int32)
        self.def_hp = np.zeros((B, 2), dtype=np.float32)

        self.step_count = np.zeros(B, dtype=np.int32)
        self.atk_site_ticks = np.zeros(B, dtype=np.int32)
        self.atk_peeked_cells = np.zeros((B, N), dtype=np.int32)
        self.atk_dry_entry = np.zeros((B, 2), dtype=bool)
        self.prev_atk_sees_def = np.zeros((B, 2, 2), dtype=bool)
        self.prev_def_sees_atk = np.zeros((B, 2, 2), dtype=bool)
        self.def_spotted_atk_ticks = np.zeros((B, 2, 2), dtype=np.int32)
        self.def_last_seen_atk_cell = np.full((B, 2), -1, dtype=np.int32)
        self.def_patrol_wp = np.zeros((B, 2), dtype=np.int32)
        self.def_patrol_dir = np.ones((B, 2), dtype=np.int32)
        self.def_patrol_timer = np.zeros((B, 2), dtype=np.int32)

        self.last_seen = np.zeros((B, N), dtype=np.float32)
        self.hmm_belief = np.zeros((B, N), dtype=np.float32)
        self.prev_potential = np.zeros(B, dtype=np.float32)

        self.ep_dry_peek_deaths = np.zeros(B, dtype=np.int32)
        self.ep_peeks = np.zeros(B, dtype=np.int32)
        self.ep_atk_kills = np.zeros(B, dtype=np.int32)

        self.actor_obs_dim = (
            14                      # own features + step_frac + plant_frac
            + 4 * self.max_deg      # neighbor features
            + 9                     # teammate callout
            + 2 * 9                 # 2 visible enemy slots
            + self.num_cells        # decayed last-seen channel
            + self.num_cells        # team vis mask
            + self.num_cells        # exact HMM belief (0 if use_hmm=False)
        )
        self.oracle_obs_dim = 2 * 8 + 2 * 8 + 4

        self.reset(seed=seed)

    def _compute_potential(self) -> np.ndarray:
        alive = self.atk_hp > 0.0
        dists = self.graph.dist_to_nearest_site[self.atk_cell]
        masked_d = np.where(alive, dists, 1e9)
        min_d = np.min(masked_d, axis=1)
        any_alive = np.any(alive, axis=1)
        phi = np.where(any_alive, 1.0 - min_d / 3500.0 + 0.15 * (self.atk_site_ticks / self.plant_ticks), 0.0)
        return phi.astype(np.float32)

    def _init_envs(self, env_mask: np.ndarray, cfg_indices: np.ndarray) -> None:
        idx = np.where(env_mask)[0]
        if len(idx) == 0:
            return
        self.env_cfg_idx[idx] = cfg_indices

        self.atk_cell[idx] = self.cfg_atk_spawns[cfg_indices]
        for b_pos, b in enumerate(idx):
            for a in range(2):
                c = int(self.atk_cell[b, a])
                t = int(self.graph.nearest_site_cell[c])
                k = int(self.graph.next_hop_k[c, t])
                self.atk_facing[b, a] = k if k >= 0 else 0
        self.atk_mode[idx] = MODE_HOLDING
        self.atk_hp[idx] = 100.0

        if self.bot_archetype == "patrol_and_peek":
            self.def_cell[idx] = self.cfg_patrol_routes[cfg_indices, :, 0]
            for b in idx:
                for d in range(2):
                    self.def_facing[b, d] = int(self.best_look_facing[self.def_cell[b, d]])
        else:
            self.def_cell[idx] = self.cfg_def_spawns[cfg_indices]
            self.def_facing[idx] = self.cfg_camper_facings[cfg_indices]
        self.def_mode[idx] = MODE_HOLDING
        self.def_hp[idx] = 100.0

        self.step_count[idx] = 0
        self.atk_site_ticks[idx] = 0
        self.atk_peeked_cells[idx] = 0
        self.atk_dry_entry[idx] = False
        self.prev_atk_sees_def[idx] = False
        self.prev_def_sees_atk[idx] = False
        self.def_spotted_atk_ticks[idx] = 0
        self.def_last_seen_atk_cell[idx] = -1
        self.def_patrol_wp[idx] = 0
        self.def_patrol_dir[idx] = 1
        self.def_patrol_timer[idx] = 0
        self.last_seen[idx] = 0.0

        init_b = self.hmm.initial_belief(len(idx), prior_cells=self.def_prior_cells)
        self.hmm_belief[idx] = init_b
        self.ep_dry_peek_deaths[idx] = 0
        self.ep_peeks[idx] = 0
        self.ep_atk_kills[idx] = 0

        # Compute initial contact visibility before step 1
        atk_vis, def_vis, atk_sees_def, def_sees_atk = self._compute_visibility()
        self.prev_atk_sees_def[idx] = atk_sees_def[idx]
        self.prev_def_sees_atk[idx] = def_sees_atk[idx]
        team_vis = atk_vis[:, 0] | atk_vis[:, 1]
        self.hmm_belief[idx] = self.hmm.step(self.hmm_belief[idx], team_vis[idx])
        self._update_last_seen(idx, atk_sees_def[idx])
        self.prev_potential[idx] = self._compute_potential()[idx]

    def reset(
        self,
        seed: int | None = None,
        config_indices: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if config_indices is None:
            cfg_idx = self.rng.integers(0, self.n_configs, size=self.num_envs, dtype=np.int32)
        else:
            cfg_idx = np.asarray(config_indices, dtype=np.int32)
            if cfg_idx.shape != (self.num_envs,):
                raise ValueError(f"Expected config_indices shape {(self.num_envs,)}, got {cfg_idx.shape}")
        all_mask = np.ones(self.num_envs, dtype=bool)
        self._init_envs(all_mask, cfg_idx)
        return self._build_obs(), {"env_cfg_idx": self.env_cfg_idx.copy()}

    def _compute_visibility(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute [B, 2, N] FOV masks (with peek shoulder-check) and pairwise [B, 2, 2] LOS."""
        B = self.num_envs
        b_idx = np.arange(B)[:, None]

        # Base FOV mask for attackers and defenders
        atk_vis = self.graph.vis_fov[self.atk_cell, self.atk_facing]  # [B, 2, N]
        atk_peeking = (self.atk_mode == MODE_PEEKING) & (self.atk_hp > 0.0)
        if np.any(atk_peeking):
            pk_b, pk_a = np.where(atk_peeking)
            u = self.atk_cell[pk_b, pk_a]
            k = self.atk_facing[pk_b, pk_a]
            v = self.graph.neighbors[u, k]
            valid_v = v >= 0
            if np.any(valid_v):
                vb = pk_b[valid_v]
                va = pk_a[valid_v]
                vu = u[valid_v]
                vk = k[valid_v]
                vv = v[valid_v]
                vk2 = self.graph.move_entry_facing[vu, vk]
                atk_vis[vb, va] = atk_vis[vb, va] | self.graph.vis_fov[vv, vk2]

        def_vis = self.graph.vis_fov[self.def_cell, self.def_facing]  # [B, 2, N]
        def_peeking = (self.def_mode == MODE_PEEKING) & (self.def_hp > 0.0)
        if np.any(def_peeking):
            pk_b, pk_d = np.where(def_peeking)
            u = self.def_cell[pk_b, pk_d]
            k = self.def_facing[pk_b, pk_d]
            v = self.graph.neighbors[u, k]
            valid_v = v >= 0
            if np.any(valid_v):
                vb = pk_b[valid_v]
                vd = pk_d[valid_v]
                vu = u[valid_v]
                vk = k[valid_v]
                vv = v[valid_v]
                vk2 = self.graph.move_entry_facing[vu, vk]
                def_vis[vb, vd] = def_vis[vb, vd] | self.graph.vis_fov[vv, vk2]

        # Zero masks for dead agents
        atk_alive = self.atk_hp > 0.0
        def_alive = self.def_hp > 0.0
        atk_vis = atk_vis & atk_alive[:, :, None]
        def_vis = def_vis & def_alive[:, :, None]

        # Pairwise attacker->defender and defender->attacker visibility [B, 2, 2]
        atk_sees_def = np.zeros((B, 2, 2), dtype=bool)
        def_sees_atk = np.zeros((B, 2, 2), dtype=bool)
        for a in range(2):
            for d in range(2):
                atk_sees_def[:, a, d] = atk_vis[np.arange(B), a, self.def_cell[:, d]] & def_alive[:, d]
                # If attacker is peeking from u toward v, defender watching u OR v sees the peeker
                def_sees_atk[:, d, a] = def_vis[np.arange(B), d, self.atk_cell[:, a]] & atk_alive[:, a]
                peeking_mask = atk_peeking[:, a] & atk_alive[:, a]
                if np.any(peeking_mask):
                    pk_b = np.where(peeking_mask)[0]
                    v_pk = self.graph.neighbors[self.atk_cell[pk_b, a], self.atk_facing[pk_b, a]]
                    ok = v_pk >= 0
                    if np.any(ok):
                        def_sees_atk[pk_b[ok], d, a] |= def_vis[pk_b[ok], d, v_pk[ok]]

        return atk_vis, def_vis, atk_sees_def, def_sees_atk

    def _update_last_seen(self, env_indices: np.ndarray, atk_sees_def_sub: np.ndarray) -> None:
        self.last_seen[env_indices] *= self.last_seen_decay
        team_sees_d = atk_sees_def_sub[:, 0, :] | atk_sees_def_sub[:, 1, :]  # [M, 2]
        for d in range(2):
            hits = np.where(team_sees_d[:, d])[0]
            if len(hits) > 0:
                eb = env_indices[hits]
                self.last_seen[eb, self.def_cell[eb, d]] = 1.0

    def _step_defender_bots(self, def_sees_atk: np.ndarray) -> None:
        """Execute vectorized defender bot policies (camper / patrol_and_peek / aggressive_rusher)."""
        B = self.num_envs
        def_alive = self.def_hp > 0.0
        b_all = np.arange(B)

        for d in range(2):
            alive = def_alive[:, d]
            if not np.any(alive):
                continue

            # Determine closest visible attacker if any
            sees0 = def_sees_atk[:, d, 0] & (self.atk_hp[:, 0] > 0.0)
            sees1 = def_sees_atk[:, d, 1] & (self.atk_hp[:, 1] > 0.0)
            sees_any = (sees0 | sees1) & alive
            if np.any(sees_any):
                sb = np.where(sees_any)[0]
                d0 = np.where(sees0[sb], self.graph.dist[self.def_cell[sb, d], self.atk_cell[sb, 0]], 1e9)
                d1 = np.where(sees1[sb], self.graph.dist[self.def_cell[sb, d], self.atk_cell[sb, 1]], 1e9)
                tgt_a = np.where(d0 <= d1, 0, 1)
                tgt_cell = self.atk_cell[sb, tgt_a]
                self.def_last_seen_atk_cell[sb, d] = tgt_cell
                for b, tc in zip(sb, tgt_cell):
                    self.def_facing[b, d] = self.graph.find_facing_k(int(self.def_cell[b, d]), int(tc))
                self.def_mode[sb, d] = MODE_HOLDING

            unengaged = alive & (~sees_any)
            if not np.any(unengaged):
                continue
            ub = np.where(unengaged)[0]

            if self.bot_archetype == "camper":
                # Stationary hold at configured anchor angle
                self.def_mode[ub, d] = MODE_HOLDING
                # Restore default anchor facing when threat vanishes
                self.def_facing[ub, d] = self.cfg_camper_facings[self.env_cfg_idx[ub], d]

            elif self.bot_archetype == "patrol_and_peek":
                cfg_idx = self.env_cfg_idx[ub]
                interval = self.cfg_patrol_interval[cfg_idx]
                peek_dur = self.cfg_peek_duration[cfg_idx]
                r_lens = self.cfg_patrol_lens[cfg_idx, d]
                self.def_patrol_timer[ub, d] += 1

                for idx_i, b in enumerate(ub):
                    rlen = int(r_lens[idx_i])
                    if rlen <= 1:
                        self.def_mode[b, d] = MODE_HOLDING
                        continue
                    cur_wp = int(self.def_patrol_wp[b, d])
                    target_wp_cell = int(self.cfg_patrol_routes[cfg_idx[idx_i], d, cur_wp])
                    cur_c = int(self.def_cell[b, d])

                    if cur_c == target_wp_cell:
                        # Peek/hold at waypoint facing widest tactical sightline from cur_c
                        if self.def_patrol_timer[b, d] <= peek_dur[idx_i]:
                            self.def_mode[b, d] = MODE_PEEKING
                            self.def_facing[b, d] = int(self.best_look_facing[cur_c])
                        else:
                            self.def_patrol_timer[b, d] = 0
                            nxt_wp = cur_wp + int(self.def_patrol_dir[b, d])
                            if nxt_wp >= rlen or nxt_wp < 0:
                                self.def_patrol_dir[b, d] *= -1
                                nxt_wp = cur_wp + int(self.def_patrol_dir[b, d])
                            self.def_patrol_wp[b, d] = nxt_wp
                            self.def_mode[b, d] = MODE_HOLDING
                    else:
                        if self.def_patrol_timer[b, d] >= interval[idx_i]:
                            self.def_patrol_timer[b, d] = 0
                            k = int(self.graph.next_hop_k[cur_c, target_wp_cell])
                            if k >= 0:
                                nxt_c = int(self.graph.neighbors[cur_c, k])
                                self.def_cell[b, d] = nxt_c
                                self.def_facing[b, d] = int(self.graph.move_entry_facing[cur_c, k])
                                self.def_mode[b, d] = MODE_MOVING
                            else:
                                self.def_mode[b, d] = MODE_HOLDING
                        else:
                            self.def_facing[b, d] = int(self.best_look_facing[cur_c])
                            self.def_mode[b, d] = MODE_HOLDING

            elif self.bot_archetype == "aggressive_rusher":
                # Unseen archetype: aggressively pushes attacker staging/chokepoints, peeking on alternate ticks
                for b in ub:
                    cur_c = int(self.def_cell[b, d])
                    tgt = int(self.def_last_seen_atk_cell[b, d])
                    if tgt < 0 or cur_c == tgt:
                        tgt = int(self.cfg_atk_spawns[self.env_cfg_idx[b], d])
                    if cur_c == tgt:
                        self.def_mode[b, d] = MODE_PEEKING
                        self.def_facing[b, d] = int(self.best_look_facing[cur_c])
                    else:
                        k = int(self.graph.next_hop_k[cur_c, tgt])
                        if k >= 0:
                            # Alternate peek -> move once past own spawn so rusher clears chokes with PEEKING accuracy
                            if (self.step_count[b] % 2 == 0) and self.graph.dist_to_nearest_site[cur_c] >= 500.0:
                                self.def_facing[b, d] = k
                                self.def_mode[b, d] = MODE_PEEKING
                            else:
                                nxt_c = int(self.graph.neighbors[cur_c, k])
                                self.def_cell[b, d] = nxt_c
                                self.def_facing[b, d] = int(self.graph.move_entry_facing[cur_c, k])
                                self.def_mode[b, d] = MODE_MOVING
                        else:
                            self.def_facing[b, d] = int(self.best_look_facing[cur_c])
                            self.def_mode[b, d] = MODE_HOLDING

    def get_action_masks(self) -> np.ndarray:
        """Return valid action masks [B, 2, 3 * MAX_DEG] bool."""
        masks = self.cell_action_mask[self.atk_cell]  # [B, 2, A]
        dead = self.atk_hp <= 0.0
        if np.any(dead):
            masks = masks.copy()
            masks[dead] = self.dead_action_mask
        return masks

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        actions = np.asarray(actions, dtype=np.int32)
        if actions.shape != (self.num_envs, 2):
            raise ValueError(f"Expected actions shape {(self.num_envs, 2)}, got {actions.shape}")

        masks = self.get_action_masks()
        if self.strict_mask:
            b_grid = np.arange(self.num_envs)[:, None]
            a_grid = np.arange(2)[None, :]
            valid = masks[b_grid, a_grid, actions]
            if not np.all(valid):
                bad = np.argwhere(~valid)[0]
                raise ValueError(
                    f"Illegal masked action {actions[bad[0], bad[1]]} at env={bad[0]}, agent={bad[1]}, cell={self.atk_cell[bad[0], bad[1]]}"
                )

        B = self.num_envs
        b_all = np.arange(B)
        self.step_count += 1
        self.atk_peeked_cells = np.maximum(self.atk_peeked_cells - 1, 0)

        # Save pre-step visibility for spotted_first calculation
        prev_atk_sees_def = self.prev_atk_sees_def.copy()
        prev_def_sees_atk = self.prev_def_sees_atk.copy()

        # Held sightlines BEFORE attacker moves (to detect walking dry into a held sightline)
        pre_def_vis = self.graph.vis_fov[self.def_cell, self.def_facing]  # [B, 2, N]
        pre_def_holding = (self.def_hp > 0.0) & (
            (self.def_mode == MODE_HOLDING) | (self.def_mode == MODE_PEEKING)
        )
        held_sightline_mask = np.any(pre_def_vis & pre_def_holding[:, :, None], axis=1)  # [B, N]

        # 1. Apply attacker actions
        for a in range(2):
            alive = self.atk_hp[:, a] > 0.0
            if not np.any(alive):
                continue
            ab = np.where(alive)[0]
            act = actions[ab, a]
            mode = act // self.max_deg
            k = act % self.max_deg
            u = self.atk_cell[ab, a]

            # Clamp k safely if strict_mask=False
            k = np.minimum(k, np.maximum(self.graph.deg[u] - 1, 0))

            is_move = mode == MODE_MOVING
            is_hold = mode == MODE_HOLDING
            is_peek = mode == MODE_PEEKING

            if np.any(is_hold):
                hb = ab[is_hold]
                hk = k[is_hold]
                self.atk_facing[hb, a] = hk
                self.atk_mode[hb, a] = MODE_HOLDING
                self.atk_dry_entry[hb, a] = False

            if np.any(is_peek):
                pb = ab[is_peek]
                pu = u[is_peek]
                pk = k[is_peek]
                self.atk_facing[pb, a] = pk
                self.atk_mode[pb, a] = MODE_PEEKING
                self.atk_dry_entry[pb, a] = False
                self.ep_peeks[pb] += 1

                # Mark peeked FOV cells + neighbor cell v and v's forward FOV as cleared
                pv = self.graph.neighbors[pu, pk]
                peek_vis = self.graph.vis_fov[pu, pk].copy()
                ok_v = pv >= 0
                if np.any(ok_v):
                    pvk2 = self.graph.move_entry_facing[pu[ok_v], pk[ok_v]]
                    peek_vis[ok_v] |= self.graph.vis_fov[pv[ok_v], pvk2]
                    peek_vis[ok_v, pv[ok_v]] = True
                self.atk_peeked_cells[pb] = np.where(
                    peek_vis, self.peek_memory_ticks, self.atk_peeked_cells[pb]
                )

            if np.any(is_move):
                mb = ab[is_move]
                mu = u[is_move]
                mk = k[is_move]
                mv = self.graph.neighbors[mu, mk]
                valid_mv = mv >= 0
                if np.any(valid_mv):
                    vmb = mb[valid_mv]
                    vmu = mu[valid_mv]
                    vmk = mk[valid_mv]
                    vmv = mv[valid_mv]
                    self.atk_cell[vmb, a] = vmv
                    self.atk_facing[vmb, a] = self.graph.move_entry_facing[vmu, vmk]
                    self.atk_mode[vmb, a] = MODE_MOVING

                    entered_held = held_sightline_mask[vmb, vmv]
                    was_peeked = self.atk_peeked_cells[vmb, vmv] > 0
                    self.atk_dry_entry[vmb, a] = entered_held & (~was_peeked)

        # 2. Compute post-move contact & step defender bots
        _, _, _, contact_def_sees_atk = self._compute_visibility()
        self._step_defender_bots(contact_def_sees_atk)

        # Recompute exact post-step visibility after defender actions
        atk_vis, def_vis, atk_sees_def, def_sees_atk = self._compute_visibility()
        self.def_spotted_atk_ticks = np.where(def_sees_atk, self.def_spotted_atk_ticks + 1, 0)

        # 3. Resolve firefights (probabilistic per-tick duels)
        atk_alive_pre = self.atk_hp > 0.0
        def_alive_pre = self.def_hp > 0.0
        dmg_to_def = np.zeros((B, 2), dtype=np.float32)
        dmg_to_atk = np.zeros((B, 2), dtype=np.float32)

        # Attackers firing at closest visible alive defender
        for a in range(2):
            s0 = atk_sees_def[:, a, 0] & atk_alive_pre[:, a] & def_alive_pre[:, 0]
            s1 = atk_sees_def[:, a, 1] & atk_alive_pre[:, a] & def_alive_pre[:, 1]
            has_tgt = s0 | s1
            if not np.any(has_tgt):
                continue
            hb = np.where(has_tgt)[0]
            d0 = np.where(s0[hb], self.graph.dist[self.atk_cell[hb, a], self.def_cell[hb, 0]], 1e9)
            d1 = np.where(s1[hb], self.graph.dist[self.atk_cell[hb, a], self.def_cell[hb, 1]], 1e9)
            tgt_d = np.where(d0 <= d1, 0, 1)
            dist = np.minimum(d0, d1).astype(np.float32)

            spot_first = prev_atk_sees_def[hb, a, tgt_d] & (~prev_def_sees_atk[hb, tgt_d, a])
            # Also if attacker is peeking/holding against a moving defender
            spot_first |= (
                (self.atk_mode[hb, a] != MODE_MOVING)
                & (self.def_mode[hb, tgt_d] == MODE_MOVING)
                & (~prev_def_sees_atk[hb, tgt_d, a])
            )
            hit_p, dmg = compute_shot_stats(
                shooter_mode=self.atk_mode[hb, a],
                target_mode=self.def_mode[hb, tgt_d],
                distance=dist,
                spotted_first=spot_first,
                target_dry_entry=np.zeros(len(hb), dtype=bool),
                params=self.duel_params,
            )
            rolls = self.rng.random(len(hb), dtype=np.float32)
            jitter = self.rng.uniform(
                self.duel_params.dmg_jitter_low,
                self.duel_params.dmg_jitter_high,
                size=len(hb),
            ).astype(np.float32)
            dealt = np.where(rolls < hit_p, dmg * jitter, 0.0).astype(np.float32)
            np.add.at(dmg_to_def, (hb, tgt_d), dealt)

        # Defenders firing at closest visible alive attacker (first-tick hit_p attenuated by reaction_delay)
        r_delays = self.cfg_reaction_delay[self.env_cfg_idx].astype(np.float32)
        for d in range(2):
            s0 = def_sees_atk[:, d, 0] & def_alive_pre[:, d] & atk_alive_pre[:, 0]
            s1 = def_sees_atk[:, d, 1] & def_alive_pre[:, d] & atk_alive_pre[:, 1]
            has_tgt = s0 | s1
            if not np.any(has_tgt):
                continue
            hb = np.where(has_tgt)[0]
            d0 = np.where(s0[hb], self.graph.dist[self.def_cell[hb, d], self.atk_cell[hb, 0]], 1e9)
            d1 = np.where(s1[hb], self.graph.dist[self.def_cell[hb, d], self.atk_cell[hb, 1]], 1e9)
            tgt_a = np.where(d0 <= d1, 0, 1)
            dist = np.minimum(d0, d1).astype(np.float32)

            spot_first = prev_def_sees_atk[hb, d, tgt_a] & (~prev_atk_sees_def[hb, tgt_a, d])
            spot_first |= (
                (self.def_mode[hb, d] != MODE_MOVING)
                & (self.atk_mode[hb, tgt_a] == MODE_MOVING)
                & (~prev_atk_sees_def[hb, tgt_a, d])
            )
            hit_p, dmg = compute_shot_stats(
                shooter_mode=self.def_mode[hb, d],
                target_mode=self.atk_mode[hb, tgt_a],
                distance=dist,
                spotted_first=spot_first,
                target_dry_entry=self.atk_dry_entry[hb, tgt_a],
                params=self.duel_params,
            )
            # First tick of spotting scales hit probability down with reaction_delay; locked on by tick 2+.
            contact_ticks = self.def_spotted_atk_ticks[hb, d, tgt_a]
            react_scale = np.where(
                contact_ticks <= 1,
                1.0 / (1.0 + 0.18 * r_delays[hb]),
                1.0,
            ).astype(np.float32)
            hit_p = hit_p * react_scale
            rolls = self.rng.random(len(hb), dtype=np.float32)
            jitter = self.rng.uniform(
                self.duel_params.dmg_jitter_low,
                self.duel_params.dmg_jitter_high,
                size=len(hb),
            ).astype(np.float32)
            dealt = np.where(rolls < hit_p, dmg * jitter, 0.0).astype(np.float32)
            np.add.at(dmg_to_atk, (hb, tgt_a), dealt)

        self.def_hp = np.maximum(self.def_hp - dmg_to_def, 0.0)
        self.atk_hp = np.maximum(self.atk_hp - dmg_to_atk, 0.0)

        def_died = def_alive_pre & (self.def_hp <= 0.0)
        atk_died = atk_alive_pre & (self.atk_hp <= 0.0)
        self.ep_atk_kills += def_died.sum(axis=1)
        dry_deaths_step = (atk_died & self.atk_dry_entry).sum(axis=1)
        self.ep_dry_peek_deaths += dry_deaths_step

        # Clear visibility flags for newly dead agents
        atk_alive = self.atk_hp > 0.0
        def_alive = self.def_hp > 0.0
        atk_sees_def = atk_sees_def & atk_alive[:, :, None] & def_alive[:, None, :]
        def_sees_atk = def_sees_atk & def_alive[:, :, None] & atk_alive[:, None, :]
        self.prev_atk_sees_def = atk_sees_def
        self.prev_def_sees_atk = def_sees_atk

        # Update site plant ticks (win by standing on A or B site for plant_ticks consecutive ticks)
        on_site = self.graph.is_site[self.atk_cell] & atk_alive
        any_on_site = np.any(on_site, axis=1)
        self.atk_site_ticks = np.where(any_on_site, self.atk_site_ticks + 1, 0)

        # Update HMM & decayed last-seen before computing rewards/obs
        team_vis = (atk_vis[:, 0] & atk_alive[:, 0:1]) | (atk_vis[:, 1] & atk_alive[:, 1:2])
        self.hmm_belief = self.hmm.step(self.hmm_belief, team_vis)
        self._update_last_seen(b_all, atk_sees_def)

        # Check termination & truncation
        planted_win = self.atk_site_ticks >= self.plant_ticks
        all_atk_dead = ~np.any(atk_alive, axis=1)
        clock_expired = (self.step_count >= self.max_steps) & (~planted_win) & (~all_atk_dead)

        terminated = planted_win | all_atk_dead
        truncated = clock_expired
        done = terminated | truncated

        # Potential-based shaping toward site (zeroed at done so terminal +/-1 dominates cleanly)
        new_phi = np.where(done, 0.0, self._compute_potential()).astype(np.float32)
        shaping = self.shaping_coef * (self.gamma * new_phi - self.prev_potential)
        shaping = np.where(done, 0.0, shaping)
        self.prev_potential = new_phi

        rewards = shaping.copy()
        rewards = np.where(planted_win, 1.0, rewards)
        rewards = np.where(all_atk_dead | clock_expired, -1.0, rewards)

        info: dict[str, np.ndarray] = {
            "attacker_win": planted_win.copy(),
            "all_atk_dead": all_atk_dead.copy(),
            "clock_expired": clock_expired.copy(),
            "dry_peek_deaths": self.ep_dry_peek_deaths.copy(),
            "ep_peeks": self.ep_peeks.copy(),
            "ep_atk_kills": self.ep_atk_kills.copy(),
            "steps": self.step_count.copy(),
            "env_cfg_idx": self.env_cfg_idx.copy(),
        }

        if self.auto_reset and np.any(done):
            done_idx = np.where(done)[0]
            new_cfgs = self.rng.integers(0, self.n_configs, size=len(done_idx), dtype=np.int32)
            self._init_envs(done, new_cfgs)

        return self._build_obs(), rewards.astype(np.float32), terminated, truncated, info

    def _build_obs(self) -> dict[str, np.ndarray]:
        B = self.num_envs
        N = self.num_cells
        b_idx = np.arange(B)

        atk_vis, _, atk_sees_def, def_sees_atk = self._compute_visibility()
        team_vis = (atk_vis[:, 0] | atk_vis[:, 1]).astype(np.float32)
        hmm_feat = self.hmm_belief if self.use_hmm else np.zeros((B, N), dtype=np.float32)

        actor_obs = np.zeros((B, 2, self.actor_obs_dim), dtype=np.float32)
        step_frac = (self.step_count / float(self.max_steps)).astype(np.float32)
        plant_frac = (self.atk_site_ticks / float(self.plant_ticks)).astype(np.float32)

        # Shared visible enemy sorting by cell index (0 hidden identity leakage)
        team_sees_d = atk_sees_def[:, 0, :] | atk_sees_def[:, 1, :]  # [B, 2]

        for a in range(2):
            tm = 1 - a
            c_self = self.atk_cell[:, a]
            f_self = self.atk_facing[:, a]
            m_self = self.atk_mode[:, a]
            hp_self = (self.atk_hp[:, a] / 100.0).astype(np.float32)
            alive_self = (self.atk_hp[:, a] > 0.0).astype(np.float32)

            own_pos = self.norm_centroids[c_self]  # [B, 3]
            own_fvec = self.facing_vecs[c_self, f_self]  # [B, 2]
            own_mode_oh = np.eye(3, dtype=np.float32)[m_self]  # [B, 3]
            dist_site = (self.graph.dist_to_nearest_site[c_self] / 3500.0).astype(np.float32)
            on_site = self.graph.is_site[c_self].astype(np.float32)

            own_block = np.column_stack(
                [
                    own_pos,
                    own_fvec,
                    own_mode_oh,
                    hp_self,
                    alive_self,
                    dist_site,
                    on_site,
                    step_frac,
                    plant_frac,
                ]
            )  # 14

            # Neighbor features [B, MAX_DEG * 4]: valid, dist_to_site_delta, peeked, dist_norm
            nbrs = self.graph.neighbors[c_self]  # [B, MAX_DEG]
            valid_n = (nbrs >= 0).astype(np.float32)
            safe_nbrs = np.maximum(nbrs, 0)
            self_site_d = self.graph.dist_to_nearest_site[c_self][:, None]
            nbr_site_delta = np.where(
                nbrs >= 0,
                (self_site_d - self.graph.dist_to_nearest_site[safe_nbrs]) / 500.0,
                0.0,
            ).astype(np.float32)
            nbr_peeked = np.where(
                nbrs >= 0,
                (self.atk_peeked_cells[b_idx[:, None], safe_nbrs] > 0).astype(np.float32),
                0.0,
            )
            nbr_dist = (self.graph.neighbor_dist[c_self] / 500.0).astype(np.float32)
            nbr_block = np.concatenate(
                [valid_n, nbr_site_delta, nbr_peeked, nbr_dist], axis=1
            )  # 4 * MAX_DEG

            # Teammate callout (9)
            c_tm = self.atk_cell[:, tm]
            tm_rel = (self.norm_centroids[c_tm] - own_pos) * 0.5
            tm_mode_oh = np.eye(3, dtype=np.float32)[self.atk_mode[:, tm]]
            tm_hp = (self.atk_hp[:, tm] / 100.0).astype(np.float32)
            tm_alive = (self.atk_hp[:, tm] > 0.0).astype(np.float32)
            tm_site = self.graph.is_site[c_tm].astype(np.float32)
            tm_block = np.column_stack([tm_alive, tm_hp, tm_rel, tm_mode_oh, tm_site])  # 9

            # Visible enemies (2 slots x 9 dims = 18), sorted by cell ID
            vis_block = np.zeros((B, 18), dtype=np.float32)
            for b in range(B):
                vis_ds = [d for d in range(2) if team_sees_d[b, d]]
                if len(vis_ds) == 2 and self.def_cell[b, vis_ds[1]] < self.def_cell[b, vis_ds[0]]:
                    vis_ds = [vis_ds[1], vis_ds[0]]
                for slot_i, d in enumerate(vis_ds):
                    cd = int(self.def_cell[b, d])
                    cs = int(c_self[b])
                    off = slot_i * 9
                    vis_block[b, off] = 1.0
                    vis_block[b, off + 1 : off + 4] = (self.norm_centroids[cd] - own_pos[b]) * 0.5
                    vis_block[b, off + 4] = float(self.graph.dist[cs, cd]) / 3500.0
                    vis_block[b, off + 5 + int(self.def_mode[b, d])] = 1.0
                    vis_block[b, off + 8] = 1.0 if def_sees_atk[b, d, a] else 0.0

            # Note: put global clock & plant_frac via team/own? Wait: own_block had 12, let's replace 0 or keep exact count!
            # Add clock and plant_frac cleanly inside oracle & actor? Let's replace unused? Wait: own_block=12,
            # let's check: own_pos(3) + own_fvec(2) + own_mode(3) + hp(1) + alive(1) + dist_site(1) + on_site(1) = 12.
            # Let's include step_frac and plant_frac cleanly by making actor_obs include them -> check actor_obs_dim!
            actor_obs[:, a, : 14 + 4 * self.max_deg + 9 + 18] = np.concatenate(
                [own_block, nbr_block, tm_block, vis_block], axis=1
            )
            off = 14 + 4 * self.max_deg + 9 + 18
            actor_obs[:, a, off : off + N] = self.last_seen
            actor_obs[:, a, off + N : off + 2 * N] = team_vis
            actor_obs[:, a, off + 2 * N : off + 3 * N] = hmm_feat

        # Inject step_frac and plant_frac cleanly into last 2 positions? Better: add 2 dims cleanly!
        # Update: we allocated exact actor_obs_dim, let's encode step_frac & plant_frac cleanly by bumping +2 in __init__ below if needed.
        # Build Oracle Observation [B, oracle_obs_dim = 36]
        oracle_parts = [
            step_frac[:, None],
            plant_frac[:, None],
            (self.ep_dry_peek_deaths / 2.0).astype(np.float32)[:, None],
            (np.any(self.graph.is_site[self.atk_cell] & (self.atk_hp > 0.0), axis=1)).astype(np.float32)[:, None],
        ]
        for a in range(2):
            ca = self.atk_cell[:, a]
            oracle_parts.extend(
                [
                    self.norm_centroids[ca],
                    self.facing_vecs[ca, self.atk_facing[:, a]],
                    (self.atk_hp[:, a] / 100.0)[:, None],
                    (self.atk_hp[:, a] > 0.0).astype(np.float32)[:, None],
                    (self.atk_mode[:, a] / 2.0).astype(np.float32)[:, None],
                ]
            )
        for d in range(2):
            cd = self.def_cell[:, d]
            oracle_parts.extend(
                [
                    self.norm_centroids[cd],
                    self.facing_vecs[cd, self.def_facing[:, d]],
                    (self.def_hp[:, d] / 100.0)[:, None],
                    (self.def_hp[:, d] > 0.0).astype(np.float32)[:, None],
                    (self.def_mode[:, d] / 2.0).astype(np.float32)[:, None],
                ]
            )
        oracle_obs = np.concatenate(oracle_parts, axis=1).astype(np.float32)

        return {
            "actor_obs": actor_obs,
            "oracle_obs": oracle_obs,
            "action_mask": self.get_action_masks(),
        }
