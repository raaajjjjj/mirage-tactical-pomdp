"""Symmetric post-plant 2v2 Mirage tactical POMDP environment (env-v0.2.0)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from mirage_pomdp.configs import ScenarioConfig
from mirage_pomdp.env import (
    MODE_HOLDING,
    MODE_MOVING,
    MODE_PEEKING,
    DuelParams,
    compute_shot_stats,
)
from mirage_pomdp.graph import MirageGraph
from mirage_pomdp.hmm import ExactGraphHMM

ENV_V2_VERSION = "v0.2.1"


@dataclass(frozen=True)
class TeamArrays:
    """Mutable per-team state views for symmetric action/obs/firefight helpers."""

    cell: np.ndarray
    facing: np.ndarray
    mode: np.ndarray
    hp: np.ndarray
    peeked_cells: np.ndarray
    dry_entry: np.ndarray
    prev_sees_opp: np.ndarray
    last_seen: np.ndarray
    hmm_belief: np.ndarray
    ep_peeks: np.ndarray
    ep_kills: np.ndarray
    ep_dry_deaths: np.ndarray


class MirageTacticalEnvV2:
    """Vectorized symmetric 2v2 POMDP with simultaneous stepping & post-plant retake/defuse."""

    def __init__(
        self,
        graph: MirageGraph,
        configs: list[ScenarioConfig],
        num_envs: int = 16,
        bot_archetype: str = "camper",
        max_steps: int = 72,
        plant_ticks: int = 3,
        fuse_ticks: int = 16,
        defuse_ticks: int = 5,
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
        self.fuse_ticks = int(fuse_ticks)
        self.defuse_ticks = int(defuse_ticks)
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
        self.atk_hmm = ExactGraphHMM(graph, p_stay=0.55)
        self.def_hmm = ExactGraphHMM(graph, p_stay=0.55)

        c_min = graph.centroids.min(axis=0, keepdims=True)
        c_span = np.maximum(graph.centroids.max(axis=0, keepdims=True) - c_min, 1.0)
        self.norm_centroids = (2.0 * (graph.centroids - c_min) / c_span - 1.0).astype(np.float32)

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

        self.cell_action_mask = np.zeros((self.num_cells, self.num_actions), dtype=bool)
        for u in range(self.num_cells):
            d_u = int(graph.deg[u])
            for mode in (MODE_MOVING, MODE_HOLDING, MODE_PEEKING):
                self.cell_action_mask[u, mode * self.max_deg : mode * self.max_deg + d_u] = True
            if d_u == 0:
                self.cell_action_mask[u, MODE_HOLDING * self.max_deg] = True
        self.dead_action_mask = np.zeros(self.num_actions, dtype=bool)
        self.dead_action_mask[MODE_HOLDING * self.max_deg] = True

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

        def_prior = sorted(
            {c for cfg in configs for c in cfg.defender_spawns}
            | set(graph.site_a_cells)
            | set(graph.site_b_cells)
            | set(graph.ct_spawn_cells)
        )
        self.def_prior_cells = tuple(def_prior)
        atk_prior = sorted(
            {c for cfg in configs for c in cfg.attacker_spawns} | set(graph.t_spawn_cells)
        )
        self.atk_prior_cells = tuple(atk_prior)
        self.site_a_set = set(graph.site_a_cells)

        B, N = self.num_envs, self.num_cells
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
        self.bomb_planted = np.zeros(B, dtype=bool)
        self.planted_cell = np.full(B, -1, dtype=np.int32)
        self.bomb_fuse_left = np.zeros(B, dtype=np.int32)
        self.def_defuse_ticks = np.zeros(B, dtype=np.int32)
        self.def_half_defused = np.zeros(B, dtype=bool)

        self.atk_peeked_cells = np.zeros((B, N), dtype=np.int32)
        self.def_peeked_cells = np.zeros((B, N), dtype=np.int32)
        self.atk_dry_entry = np.zeros((B, 2), dtype=bool)
        self.def_dry_entry = np.zeros((B, 2), dtype=bool)
        self.prev_atk_sees_def = np.zeros((B, 2, 2), dtype=bool)
        self.prev_def_sees_atk = np.zeros((B, 2, 2), dtype=bool)
        self.def_spotted_atk_ticks = np.zeros((B, 2, 2), dtype=np.int32)
        self.atk_spotted_def_ticks = np.zeros((B, 2, 2), dtype=np.int32)
        self.def_last_seen_atk_cell = np.full((B, 2), -1, dtype=np.int32)
        self.def_patrol_wp = np.zeros((B, 2), dtype=np.int32)
        self.def_patrol_dir = np.ones((B, 2), dtype=np.int32)
        self.def_patrol_timer = np.zeros((B, 2), dtype=np.int32)

        self.last_seen = np.zeros((B, N), dtype=np.float32)
        self.def_last_seen = np.zeros((B, N), dtype=np.float32)
        self.hmm_belief = np.zeros((B, N), dtype=np.float32)
        self.def_hmm_belief = np.zeros((B, N), dtype=np.float32)

        self.prev_atk_potential = np.zeros(B, dtype=np.float32)
        self.prev_def_potential = np.zeros(B, dtype=np.float32)

        self.ep_dry_peek_deaths = np.zeros(B, dtype=np.int32)
        self.ep_def_dry_deaths = np.zeros(B, dtype=np.int32)
        self.ep_peeks = np.zeros(B, dtype=np.int32)
        self.ep_def_peeks = np.zeros(B, dtype=np.int32)
        self.ep_atk_kills = np.zeros(B, dtype=np.int32)
        self.ep_def_kills = np.zeros(B, dtype=np.int32)

        self.atk_team = TeamArrays(
            cell=self.atk_cell,
            facing=self.atk_facing,
            mode=self.atk_mode,
            hp=self.atk_hp,
            peeked_cells=self.atk_peeked_cells,
            dry_entry=self.atk_dry_entry,
            prev_sees_opp=self.prev_atk_sees_def,
            last_seen=self.last_seen,
            hmm_belief=self.hmm_belief,
            ep_peeks=self.ep_peeks,
            ep_kills=self.ep_atk_kills,
            ep_dry_deaths=self.ep_dry_peek_deaths,
        )
        self.def_team = TeamArrays(
            cell=self.def_cell,
            facing=self.def_facing,
            mode=self.def_mode,
            hp=self.def_hp,
            peeked_cells=self.def_peeked_cells,
            dry_entry=self.def_dry_entry,
            prev_sees_opp=self.prev_def_sees_atk,
            last_seen=self.def_last_seen,
            hmm_belief=self.def_hmm_belief,
            ep_peeks=self.ep_def_peeks,
            ep_kills=self.ep_def_kills,
            ep_dry_deaths=self.ep_def_dry_deaths,
        )

        # Symmetric observation & oracle dimensions across both Attackers & Defenders
        self.tactical_dim = 18 + 4 * self.max_deg + 9 + 18  # 93 when MAX_DEG=12
        self.actor_obs_dim = self.tactical_dim + 3 * self.num_cells  # 579
        self.oracle_obs_dim = 8 + 4 * 8  # 40

        self.reset(seed=seed)

    def _compute_atk_potential(self) -> np.ndarray:
        alive = self.atk_hp > 0.0
        any_alive = np.any(alive, axis=1)
        dists = self.graph.dist_to_nearest_site[self.atk_cell]
        min_d = np.min(np.where(alive, dists, 1e9), axis=1)
        pre = np.where(any_alive, 1.0 - min_d / 3500.0 + 0.15 * (self.atk_site_ticks / self.plant_ticks), 0.0)
        return np.where(self.bomb_planted, 1.15, pre).astype(np.float32)

    def _compute_def_potential(self) -> np.ndarray:
        alive = self.def_hp > 0.0
        any_alive = np.any(alive, axis=1)
        out = np.zeros(self.num_envs, dtype=np.float32)
        pb = np.where(self.bomb_planted & any_alive)[0]
        if len(pb) > 0:
            pc = self.planted_cell[pb]
            d0 = np.where(alive[pb, 0], self.graph.dist[self.def_cell[pb, 0], pc], 1e9)
            d1 = np.where(alive[pb, 1], self.graph.dist[self.def_cell[pb, 1], pc], 1e9)
            min_d = np.minimum(d0, d1)
            out[pb] = (
                1.0 * (1.0 - min_d / 6000.0)
                + 0.60 * (self.def_defuse_ticks[pb] / float(self.defuse_ticks))
            ).astype(np.float32)
        return out

    def _init_envs(self, env_mask: np.ndarray, cfg_indices: np.ndarray) -> None:
        idx = np.where(env_mask)[0]
        if len(idx) == 0:
            return
        self.env_cfg_idx[idx] = cfg_indices

        self.atk_cell[idx] = self.cfg_atk_spawns[cfg_indices]
        for b in idx:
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
        self.bomb_planted[idx] = False
        self.planted_cell[idx] = -1
        self.bomb_fuse_left[idx] = 0
        self.def_defuse_ticks[idx] = 0
        self.def_half_defused[idx] = False

        self.atk_peeked_cells[idx] = 0
        self.def_peeked_cells[idx] = 0
        self.atk_dry_entry[idx] = False
        self.def_dry_entry[idx] = False
        self.prev_atk_sees_def[idx] = False
        self.prev_def_sees_atk[idx] = False
        self.def_spotted_atk_ticks[idx] = 0
        self.atk_spotted_def_ticks[idx] = 0
        self.def_last_seen_atk_cell[idx] = -1
        self.def_patrol_wp[idx] = 0
        self.def_patrol_dir[idx] = 1
        self.def_patrol_timer[idx] = 0
        self.last_seen[idx] = 0.0
        self.def_last_seen[idx] = 0.0

        self.hmm_belief[idx] = self.atk_hmm.initial_belief(len(idx), prior_cells=self.def_prior_cells)
        self.def_hmm_belief[idx] = self.def_hmm.initial_belief(len(idx), prior_cells=self.atk_prior_cells)

        self.ep_dry_peek_deaths[idx] = 0
        self.ep_def_dry_deaths[idx] = 0
        self.ep_peeks[idx] = 0
        self.ep_def_peeks[idx] = 0
        self.ep_atk_kills[idx] = 0
        self.ep_def_kills[idx] = 0

        atk_vis, def_vis, atk_sees_def, def_sees_atk = self._compute_visibility()
        self.prev_atk_sees_def[idx] = atk_sees_def[idx]
        self.prev_def_sees_atk[idx] = def_sees_atk[idx]
        atk_tvis = atk_vis[:, 0] | atk_vis[:, 1]
        def_tvis = def_vis[:, 0] | def_vis[:, 1]
        self.hmm_belief[idx] = self.atk_hmm.step(self.hmm_belief[idx], atk_tvis[idx])
        self.def_hmm_belief[idx] = self.def_hmm.step(self.def_hmm_belief[idx], def_tvis[idx])
        self._update_last_seen(self.last_seen, self.def_cell, idx, atk_sees_def[idx])
        self._update_last_seen(self.def_last_seen, self.atk_cell, idx, def_sees_atk[idx])
        self.prev_atk_potential[idx] = self._compute_atk_potential()[idx]
        self.prev_def_potential[idx] = self._compute_def_potential()[idx]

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
        self._init_envs(np.ones(self.num_envs, dtype=bool), cfg_idx)
        return self._build_obs(), {"env_cfg_idx": self.env_cfg_idx.copy()}

    def _side_vis_and_los(
        self,
        team: TeamArrays,
        opp: TeamArrays,
    ) -> tuple[np.ndarray, np.ndarray]:
        B = self.num_envs
        vis = self.graph.vis_fov[team.cell, team.facing]
        peeking = (team.mode == MODE_PEEKING) & (team.hp > 0.0)
        if np.any(peeking):
            pk_b, pk_i = np.where(peeking)
            u = team.cell[pk_b, pk_i]
            k = team.facing[pk_b, pk_i]
            v = self.graph.neighbors[u, k]
            valid_v = v >= 0
            if np.any(valid_v):
                vb, vi = pk_b[valid_v], pk_i[valid_v]
                vk2 = self.graph.move_entry_facing[u[valid_v], k[valid_v]]
                vis[vb, vi] = vis[vb, vi] | self.graph.vis_fov[v[valid_v], vk2]
        alive = team.hp > 0.0
        opp_alive = opp.hp > 0.0
        vis = vis & alive[:, :, None]

        sees_opp = np.zeros((B, 2, 2), dtype=bool)
        b_all = np.arange(B)
        opp_peeking = (opp.mode == MODE_PEEKING) & opp_alive
        for i in range(2):
            for j in range(2):
                sees_opp[:, i, j] = vis[b_all, i, opp.cell[:, j]] & opp_alive[:, j]
                if np.any(opp_peeking[:, j]):
                    pk_b = np.where(opp_peeking[:, j])[0]
                    v_pk = self.graph.neighbors[opp.cell[pk_b, j], opp.facing[pk_b, j]]
                    ok = v_pk >= 0
                    if np.any(ok):
                        sees_opp[pk_b[ok], i, j] |= vis[pk_b[ok], i, v_pk[ok]]
        return vis, sees_opp

    def _compute_visibility(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        atk_vis, atk_sees_def = self._side_vis_and_los(self.atk_team, self.def_team)
        def_vis, def_sees_atk = self._side_vis_and_los(self.def_team, self.atk_team)
        return atk_vis, def_vis, atk_sees_def, def_sees_atk

    def _update_last_seen(
        self,
        last_seen_buf: np.ndarray,
        opp_cell: np.ndarray,
        env_indices: np.ndarray,
        team_sees_opp_sub: np.ndarray,
    ) -> None:
        last_seen_buf[env_indices] *= self.last_seen_decay
        seen_flag = team_sees_opp_sub[:, 0, :] | team_sees_opp_sub[:, 1, :]
        for j in range(2):
            hits = np.where(seen_flag[:, j])[0]
            if len(hits) > 0:
                eb = env_indices[hits]
                last_seen_buf[eb, opp_cell[eb, j]] = 1.0

    def get_action_masks(self) -> np.ndarray:
        return self._get_team_masks(self.atk_cell, self.atk_hp)

    def get_def_action_masks(self) -> np.ndarray:
        return self._get_team_masks(self.def_cell, self.def_hp)

    def _get_team_masks(self, cells: np.ndarray, hp: np.ndarray) -> np.ndarray:
        masks = self.cell_action_mask[cells]
        dead = hp <= 0.0
        if np.any(dead):
            masks = masks.copy()
            masks[dead] = self.dead_action_mask
        return masks

    def _compute_scripted_def_actions(self, pre_def_sees_atk: np.ndarray) -> np.ndarray:
        """Vectorized scripted defender actions with pre-plant archetypes + post-plant retake."""
        B, M = self.num_envs, self.max_deg
        actions = np.zeros((B, 2), dtype=np.int32)
        interval = self.cfg_patrol_interval[self.env_cfg_idx]
        peek_dur = self.cfg_peek_duration[self.env_cfg_idx]

        for d in range(2):
            for b in range(B):
                if self.def_hp[b, d] <= 0.0:
                    actions[b, d] = MODE_HOLDING * M
                    continue
                cur_c = int(self.def_cell[b, d])
                sees0 = pre_def_sees_atk[b, d, 0] and (self.atk_hp[b, 0] > 0.0)
                sees1 = pre_def_sees_atk[b, d, 1] and (self.atk_hp[b, 1] > 0.0)

                if sees0 or sees1:
                    if sees0 and sees1:
                        d0 = self.graph.dist[cur_c, int(self.atk_cell[b, 0])]
                        d1 = self.graph.dist[cur_c, int(self.atk_cell[b, 1])]
                        tgt_a = 0 if d0 <= d1 else 1
                    else:
                        tgt_a = 0 if sees0 else 1
                    atk_c = int(self.atk_cell[b, tgt_a])
                    self.def_last_seen_atk_cell[b, d] = atk_c
                    actions[b, d] = MODE_HOLDING * M + self.graph.find_facing_k(cur_c, atk_c)
                    continue

                # Post-plant: scripted defenders retake planted_cell, peek contested, stick defuse on bomb
                if self.bomb_planted[b]:
                    bomb_c = int(self.planted_cell[b])
                    if cur_c == bomb_c:
                        actions[b, d] = MODE_HOLDING * M + min(
                            int(self.best_look_facing[cur_c]), max(int(self.graph.deg[cur_c]) - 1, 0)
                        )
                        continue
                    k = int(self.graph.next_hop_k[cur_c, bomb_c])
                    if k < 0:
                        actions[b, d] = MODE_HOLDING * M
                    else:
                        nxt = int(self.graph.neighbors[cur_c, k])
                        urgent = int(self.bomb_fuse_left[b]) <= (self.defuse_ticks + 8)
                        near_site = float(self.graph.dist[nxt, bomb_c]) <= 650.0
                        if near_site and not urgent and self.def_peeked_cells[b, nxt] <= 1:
                            actions[b, d] = MODE_PEEKING * M + k
                        else:
                            actions[b, d] = MODE_MOVING * M + k
                    continue

                if self.bot_archetype == "camper":
                    k_cam = int(self.cfg_camper_facings[self.env_cfg_idx[b], d])
                    actions[b, d] = MODE_HOLDING * M + min(k_cam, max(int(self.graph.deg[cur_c]) - 1, 0))
                elif self.bot_archetype == "patrol_and_peek":
                    self.def_patrol_timer[b, d] += 1
                    rlen = int(self.cfg_patrol_lens[self.env_cfg_idx[b], d])
                    wp_i = int(self.def_patrol_wp[b, d])
                    target_wp = int(self.cfg_patrol_routes[self.env_cfg_idx[b], d, wp_i])
                    if cur_c == target_wp:
                        if rlen > 1:
                            nxt_wp = wp_i + int(self.def_patrol_dir[b, d])
                            if nxt_wp >= rlen or nxt_wp < 0:
                                self.def_patrol_dir[b, d] *= -1
                                nxt_wp = wp_i + int(self.def_patrol_dir[b, d])
                            self.def_patrol_wp[b, d] = np.clip(nxt_wp, 0, max(rlen - 1, 0))
                        if self.def_patrol_timer[b, d] <= peek_dur[b]:
                            actions[b, d] = MODE_PEEKING * M + int(self.best_look_facing[cur_c])
                        else:
                            self.def_patrol_timer[b, d] = 0
                            actions[b, d] = MODE_HOLDING * M + int(self.best_look_facing[cur_c])
                    else:
                        if self.def_patrol_timer[b, d] >= interval[b]:
                            self.def_patrol_timer[b, d] = 0
                            k = int(self.graph.next_hop_k[cur_c, target_wp])
                            actions[b, d] = (MODE_MOVING * M + k) if k >= 0 else (MODE_HOLDING * M)
                        else:
                            actions[b, d] = MODE_HOLDING * M + int(self.best_look_facing[cur_c])
                else:  # aggressive_rusher
                    tgt = int(self.def_last_seen_atk_cell[b, d])
                    if tgt < 0 or cur_c == tgt:
                        tgt = int(self.cfg_atk_spawns[self.env_cfg_idx[b], d])
                    if cur_c == tgt:
                        actions[b, d] = MODE_PEEKING * M + int(self.best_look_facing[cur_c])
                    else:
                        k = int(self.graph.next_hop_k[cur_c, tgt])
                        if k >= 0:
                            if (self.step_count[b] % 2 == 0) and self.graph.dist_to_nearest_site[cur_c] >= 500.0:
                                actions[b, d] = MODE_PEEKING * M + k
                            else:
                                actions[b, d] = MODE_MOVING * M + k
                        else:
                            actions[b, d] = MODE_HOLDING * M + int(self.best_look_facing[cur_c])
        return actions

    def _apply_team_actions(
        self,
        team: TeamArrays,
        actions: np.ndarray,
        opp_held_sightlines: np.ndarray,
    ) -> None:
        for i in range(2):
            alive = team.hp[:, i] > 0.0
            if not np.any(alive):
                continue
            ab = np.where(alive)[0]
            act = actions[ab, i]
            mode = act // self.max_deg
            u = team.cell[ab, i]
            k = np.minimum(act % self.max_deg, np.maximum(self.graph.deg[u] - 1, 0))

            is_hold = mode == MODE_HOLDING
            is_peek = mode == MODE_PEEKING
            is_move = mode == MODE_MOVING

            if np.any(is_hold):
                hb = ab[is_hold]
                team.facing[hb, i] = k[is_hold]
                team.mode[hb, i] = MODE_HOLDING
                team.dry_entry[hb, i] = False

            if np.any(is_peek):
                pb = ab[is_peek]
                pu = u[is_peek]
                pk = k[is_peek]
                team.facing[pb, i] = pk
                team.mode[pb, i] = MODE_PEEKING
                team.dry_entry[pb, i] = False
                team.ep_peeks[pb] += 1

                pv = self.graph.neighbors[pu, pk]
                peek_vis = self.graph.vis_fov[pu, pk].copy()
                ok_v = pv >= 0
                if np.any(ok_v):
                    pvk2 = self.graph.move_entry_facing[pu[ok_v], pk[ok_v]]
                    peek_vis[ok_v] |= self.graph.vis_fov[pv[ok_v], pvk2]
                    peek_vis[ok_v, pv[ok_v]] = True
                team.peeked_cells[pb] = np.where(
                    peek_vis, self.peek_memory_ticks, team.peeked_cells[pb]
                )

            if np.any(is_move):
                mb = ab[is_move]
                mu = u[is_move]
                mk = k[is_move]
                mv = self.graph.neighbors[mu, mk]
                valid_mv = mv >= 0
                if np.any(valid_mv):
                    vmb = mb[valid_mv]
                    vmv = mv[valid_mv]
                    team.cell[vmb, i] = vmv
                    team.facing[vmb, i] = self.graph.move_entry_facing[mu[valid_mv], mk[valid_mv]]
                    team.mode[vmb, i] = MODE_MOVING
                    entered_held = opp_held_sightlines[vmb, vmv]
                    was_peeked = team.peeked_cells[vmb, vmv] > 0
                    team.dry_entry[vmb, i] = entered_held & (~was_peeked)

    def _resolve_team_fire(
        self,
        shooter: TeamArrays,
        target: TeamArrays,
        shooter_sees_tgt: np.ndarray,
        spotted_ticks: np.ndarray,
        apply_reaction_delay: bool,
    ) -> np.ndarray:
        B = self.num_envs
        dmg_to_tgt = np.zeros((B, 2), dtype=np.float32)
        s_alive = shooter.hp > 0.0
        t_alive = target.hp > 0.0
        r_delays = self.cfg_reaction_delay[self.env_cfg_idx].astype(np.float32)

        for s in range(2):
            has_tgt = s_alive[:, s] & (
                (shooter_sees_tgt[:, s, 0] & t_alive[:, 0])
                | (shooter_sees_tgt[:, s, 1] & t_alive[:, 1])
            )
            if not np.any(has_tgt):
                continue
            hb = np.where(has_tgt)[0]
            sc = shooter.cell[hb, s]
            c0 = shooter_sees_tgt[hb, s, 0] & t_alive[hb, 0]
            c1 = shooter_sees_tgt[hb, s, 1] & t_alive[hb, 1]
            d0 = np.where(c0, self.graph.dist[sc, target.cell[hb, 0]], 1e9)
            d1 = np.where(c1, self.graph.dist[sc, target.cell[hb, 1]], 1e9)
            tgt_j = np.where(d0 <= d1, 0, 1)
            dist = np.minimum(d0, d1)

            spot_first = shooter.prev_sees_opp[hb, s, tgt_j] & (~target.prev_sees_opp[hb, tgt_j, s])
            hit_p, dmg = compute_shot_stats(
                shooter_mode=shooter.mode[hb, s],
                target_mode=target.mode[hb, tgt_j],
                distance=dist,
                spotted_first=spot_first,
                target_dry_entry=target.dry_entry[hb, tgt_j],
                params=self.duel_params,
            )
            if apply_reaction_delay:
                ct = spotted_ticks[hb, s, tgt_j]
                react_scale = np.where(ct <= 1, 1.0 / (1.0 + 0.18 * r_delays[hb]), 1.0).astype(np.float32)
                hit_p = hit_p * react_scale
            rolls = self.rng.random(len(hb), dtype=np.float32)
            jitter = self.rng.uniform(
                self.duel_params.dmg_jitter_low,
                self.duel_params.dmg_jitter_high,
                size=len(hb),
            ).astype(np.float32)
            dealt = np.where(rolls < hit_p, dmg * jitter, 0.0).astype(np.float32)
            np.add.at(dmg_to_tgt, (hb, tgt_j), dealt)
        return dmg_to_tgt

    def step(
        self,
        atk_actions: np.ndarray,
        def_actions: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        atk_actions = np.asarray(atk_actions, dtype=np.int32)
        if atk_actions.shape != (self.num_envs, 2):
            raise ValueError(f"Expected atk_actions shape {(self.num_envs, 2)}, got {atk_actions.shape}")

        if self.strict_mask:
            masks = self.get_action_masks()
            b_grid = np.arange(self.num_envs)[:, None]
            a_grid = np.arange(2)[None, :]
            if not np.all(masks[b_grid, a_grid, atk_actions]):
                raise ValueError("Illegal masked attacker action")

        B = self.num_envs
        b_all = np.arange(B)
        self.step_count += 1
        np.maximum(self.atk_peeked_cells - 1, 0, out=self.atk_peeked_cells)
        np.maximum(self.def_peeked_cells - 1, 0, out=self.def_peeked_cells)

        # Freeze pre-step visibility & held sightlines BEFORE either team moves (simultaneous step)
        _, _, pre_atk_sees_def, pre_def_sees_atk = self._compute_visibility()
        self.prev_atk_sees_def[:] = pre_atk_sees_def
        self.prev_def_sees_atk[:] = pre_def_sees_atk

        pre_def_vis = self.graph.vis_fov[self.def_cell, self.def_facing]
        pre_def_hold = (self.def_hp > 0.0) & ((self.def_mode == MODE_HOLDING) | (self.def_mode == MODE_PEEKING))
        held_def_mask = np.any(pre_def_vis & pre_def_hold[:, :, None], axis=1)

        pre_atk_vis = self.graph.vis_fov[self.atk_cell, self.atk_facing]
        pre_atk_hold = (self.atk_hp > 0.0) & ((self.atk_mode == MODE_HOLDING) | (self.atk_mode == MODE_PEEKING))
        held_atk_mask = np.any(pre_atk_vis & pre_atk_hold[:, :, None], axis=1)

        is_scripted_def = def_actions is None
        if def_actions is None:
            def_act_arr = self._compute_scripted_def_actions(pre_def_sees_atk)
        else:
            def_act_arr = np.asarray(def_actions, dtype=np.int32)
            if def_act_arr.shape != (B, 2):
                raise ValueError(f"Expected def_actions shape {(B, 2)}, got {def_act_arr.shape}")
            if self.strict_mask:
                dmasks = self.get_def_action_masks()
                b_grid = np.arange(B)[:, None]
                a_grid = np.arange(2)[None, :]
                if not np.all(dmasks[b_grid, a_grid, def_act_arr]):
                    raise ValueError("Illegal masked defender action")

        # Apply BOTH sides simultaneously against pre-step held sightlines
        self._apply_team_actions(self.atk_team, atk_actions, held_def_mask)
        self._apply_team_actions(self.def_team, def_act_arr, held_atk_mask)

        # Post-move visibility & symmetric firefights
        atk_vis, def_vis, atk_sees_def, def_sees_atk = self._compute_visibility()
        self.def_spotted_atk_ticks = np.where(def_sees_atk, self.def_spotted_atk_ticks + 1, 0)
        self.atk_spotted_def_ticks = np.where(atk_sees_def, self.atk_spotted_def_ticks + 1, 0)

        atk_alive_pre = self.atk_hp > 0.0
        def_alive_pre = self.def_hp > 0.0
        dmg_to_def = self._resolve_team_fire(self.atk_team, self.def_team, atk_sees_def, self.atk_spotted_def_ticks, False)
        dmg_to_atk = self._resolve_team_fire(self.def_team, self.atk_team, def_sees_atk, self.def_spotted_atk_ticks, is_scripted_def)

        np.maximum(self.def_hp - dmg_to_def, 0.0, out=self.def_hp)
        np.maximum(self.atk_hp - dmg_to_atk, 0.0, out=self.atk_hp)

        def_died = def_alive_pre & (self.def_hp <= 0.0)
        atk_died = atk_alive_pre & (self.atk_hp <= 0.0)
        self.ep_atk_kills += def_died.sum(axis=1)
        self.ep_def_kills += atk_died.sum(axis=1)
        self.ep_dry_peek_deaths += (atk_died & self.atk_dry_entry).sum(axis=1)
        self.ep_def_dry_deaths += (def_died & self.def_dry_entry).sum(axis=1)

        atk_alive = self.atk_hp > 0.0
        def_alive = self.def_hp > 0.0
        atk_sees_def = atk_sees_def & atk_alive[:, :, None] & def_alive[:, None, :]
        def_sees_atk = def_sees_atk & def_alive[:, :, None] & atk_alive[:, None, :]
        self.prev_atk_sees_def[:] = atk_sees_def
        self.prev_def_sees_atk[:] = def_sees_atk

        # Bomb plant / fuse / defuse state machine
        was_planted = self.bomb_planted.copy()

        # Pre-plant progress
        not_planted = ~self.bomb_planted
        on_site_atk = self.graph.is_site[self.atk_cell] & atk_alive
        any_on_site = np.any(on_site_atk, axis=1) & not_planted
        self.atk_site_ticks = np.where(not_planted, np.where(any_on_site, self.atk_site_ticks + 1, 0), self.atk_site_ticks)

        newly_planted = not_planted & (self.atk_site_ticks >= self.plant_ticks)
        if np.any(newly_planted):
            np_idx = np.where(newly_planted)[0]
            for b in np_idx:
                p_cell = int(self.atk_cell[b, 0]) if on_site_atk[b, 0] else int(self.atk_cell[b, 1])
                self.planted_cell[b] = p_cell
                # Blend bomb-site audio cue into defender HMM
                cue = np.zeros(self.num_cells, dtype=np.float32)
                cue[p_cell] = 0.5
                d_p = int(self.graph.deg[p_cell])
                if d_p > 0:
                    nbrs_p = self.graph.neighbors[p_cell, :d_p]
                    cue[nbrs_p] = 0.5 / float(d_p)
                else:
                    cue[p_cell] = 1.0
                self.def_hmm_belief[b] = 0.65 * cue + 0.35 * self.def_hmm_belief[b]
            self.bomb_planted[np_idx] = True
            self.bomb_fuse_left[np_idx] = self.fuse_ticks
            self.def_defuse_ticks[np_idx] = 0
            self.def_half_defused[np_idx] = False
            # Anchor defender potential to 0 change on plant transition tick
            self.prev_def_potential[np_idx] = self._compute_def_potential()[np_idx]

        # Post-plant countdown & defusal with halfway checkpoint (skip decrement on plant tick)
        already_planted = was_planted
        if np.any(already_planted):
            ap_idx = np.where(already_planted)[0]
            self.bomb_fuse_left[ap_idx] -= 1
            on_bomb_hold = (
                (self.def_cell[ap_idx] == self.planted_cell[ap_idx, None])
                & def_alive[ap_idx]
                & (self.def_mode[ap_idx] == MODE_HOLDING)
            )
            any_defusing = np.any(on_bomb_hold, axis=1)
            half_ticks = self.defuse_ticks // 2
            floor_ticks = np.where(self.def_half_defused[ap_idx], half_ticks, 0)
            self.def_defuse_ticks[ap_idx] = np.where(
                any_defusing, self.def_defuse_ticks[ap_idx] + 1, floor_ticks
            )
            self.def_half_defused[ap_idx] |= self.def_defuse_ticks[ap_idx] >= half_ticks

        # Update both HMMs and last-seen channels
        atk_tvis = (atk_vis[:, 0] & atk_alive[:, 0:1]) | (atk_vis[:, 1] & atk_alive[:, 1:2])
        def_tvis = (def_vis[:, 0] & def_alive[:, 0:1]) | (def_vis[:, 1] & def_alive[:, 1:2])
        self.hmm_belief[:] = self.atk_hmm.step(self.hmm_belief, atk_tvis)
        self.def_hmm_belief[:] = self.def_hmm.step(self.def_hmm_belief, def_tvis)
        self._update_last_seen(self.last_seen, self.def_cell, b_all, atk_sees_def)
        self._update_last_seen(self.def_last_seen, self.atk_cell, b_all, def_sees_atk)

        # Terminal conditions
        all_atk_dead = ~np.any(atk_alive, axis=1)
        all_def_dead = ~np.any(def_alive, axis=1)
        pre_plant_clock_exp = (~self.bomb_planted) & (self.step_count >= self.max_steps) & (~all_atk_dead)

        defused = self.bomb_planted & (self.def_defuse_ticks >= self.defuse_ticks)
        fuse_detonated = self.bomb_planted & (~defused) & ((self.bomb_fuse_left <= 0) | all_def_dead)

        atk_win = fuse_detonated
        def_win = defused | ((~self.bomb_planted) & (all_atk_dead | pre_plant_clock_exp))

        terminated = atk_win | defused | ((~self.bomb_planted) & all_atk_dead)
        truncated = pre_plant_clock_exp & (~terminated)
        done = terminated | truncated

        # Potential-based shaping
        new_atk_phi = np.where(done, 0.0, self._compute_atk_potential()).astype(np.float32)
        atk_shap = np.where(done, 0.0, self.shaping_coef * (self.gamma * new_atk_phi - self.prev_atk_potential))
        self.prev_atk_potential = new_atk_phi

        new_def_phi = np.where(done, 0.0, self._compute_def_potential()).astype(np.float32)
        def_shap = np.where(
            done | newly_planted,
            0.0,
            self.shaping_coef * (self.gamma * new_def_phi - self.prev_def_potential),
        )
        self.prev_def_potential = new_def_phi

        atk_rew = np.where(atk_win, 1.0, np.where(def_win, -1.0, atk_shap)).astype(np.float32)
        def_rew = np.where(def_win, 1.0, np.where(atk_win, -1.0, def_shap)).astype(np.float32)

        info: dict[str, np.ndarray] = {
            "attacker_win": atk_win.copy(),
            "defender_win": def_win.copy(),
            "bomb_planted": self.bomb_planted.copy(),
            "defused": defused.copy(),
            "fuse_detonated": fuse_detonated.copy(),
            "all_atk_dead": all_atk_dead.copy(),
            "all_def_dead": all_def_dead.copy(),
            "clock_expired": pre_plant_clock_exp.copy(),
            "dry_peek_deaths": self.ep_dry_peek_deaths.copy(),
            "def_dry_deaths": self.ep_def_dry_deaths.copy(),
            "ep_peeks": self.ep_peeks.copy(),
            "ep_def_peeks": self.ep_def_peeks.copy(),
            "ep_atk_kills": self.ep_atk_kills.copy(),
            "ep_def_kills": self.ep_def_kills.copy(),
            "steps": self.step_count.copy(),
            "env_cfg_idx": self.env_cfg_idx.copy(),
            "def_reward": def_rew,
        }

        if self.auto_reset and np.any(done):
            done_idx = np.where(done)[0]
            new_cfgs = self.rng.integers(0, self.n_configs, size=len(done_idx), dtype=np.int32)
            self._init_envs(done, new_cfgs)

        return self._build_obs(), atk_rew, terminated, truncated, info

    def _build_team_actor_obs(
        self,
        team: TeamArrays,
        opp: TeamArrays,
        team_vis_arr: np.ndarray,
        team_sees_opp: np.ndarray,
        opp_sees_team: np.ndarray,
        role_is_def: float,
    ) -> np.ndarray:
        B, N = self.num_envs, self.num_cells
        b_idx = np.arange(B)
        obs = np.zeros((B, 2, self.actor_obs_dim), dtype=np.float32)

        step_frac = (self.step_count / float(self.max_steps)).astype(np.float32)
        plant_frac = np.where(
            self.bomb_planted, 1.0, self.atk_site_ticks / float(self.plant_ticks)
        ).astype(np.float32)
        bomb_f = self.bomb_planted.astype(np.float32)
        fuse_f = np.where(
            self.bomb_planted, self.bomb_fuse_left / float(self.fuse_ticks), 0.0
        ).astype(np.float32)
        defuse_f = np.where(
            self.bomb_planted, self.def_defuse_ticks / float(self.defuse_ticks), 0.0
        ).astype(np.float32)
        role_col = np.full(B, role_is_def, dtype=np.float32)

        tvis_union = (team_vis_arr[:, 0] | team_vis_arr[:, 1]).astype(np.float32)
        hmm_feat = team.hmm_belief if self.use_hmm else np.zeros((B, N), dtype=np.float32)
        team_sees_j = team_sees_opp[:, 0, :] | team_sees_opp[:, 1, :]

        # Target distance map per env (nearest site pre-plant, planted_cell post-plant)
        target_dist_map = np.broadcast_to(self.graph.dist_to_nearest_site[None, :], (B, N)).copy()
        on_target_map = np.broadcast_to(self.graph.is_site[None, :], (B, N)).copy()
        pb = np.where(self.bomb_planted)[0]
        if len(pb) > 0:
            pc = self.planted_cell[pb]
            target_dist_map[pb] = self.graph.dist[pc]
            on_target_map[pb] = False
            on_target_map[pb, pc] = True

        for a in range(2):
            tm = 1 - a
            c_self = team.cell[:, a]
            own_pos = self.norm_centroids[c_self]
            own_fvec = self.facing_vecs[c_self, team.facing[:, a]]
            own_mode_oh = np.eye(3, dtype=np.float32)[team.mode[:, a]]
            hp_self = (team.hp[:, a] / 100.0).astype(np.float32)
            alive_self = (team.hp[:, a] > 0.0).astype(np.float32)
            dist_tgt = (target_dist_map[b_idx, c_self] / 3500.0).astype(np.float32)
            on_tgt = on_target_map[b_idx, c_self].astype(np.float32)

            own_block = np.column_stack(
                [
                    own_pos,
                    own_fvec,
                    own_mode_oh,
                    hp_self,
                    alive_self,
                    dist_tgt,
                    on_tgt,
                    step_frac,
                    plant_frac,
                    role_col,
                    bomb_f,
                    fuse_f,
                    defuse_f,
                ]
            )  # 18

            nbrs = self.graph.neighbors[c_self]
            valid_n = (nbrs >= 0).astype(np.float32)
            safe_nbrs = np.maximum(nbrs, 0)
            self_d = target_dist_map[b_idx, c_self][:, None]
            nbr_d = target_dist_map[b_idx[:, None], safe_nbrs]
            nbr_delta = np.where(nbrs >= 0, (self_d - nbr_d) / 500.0, 0.0).astype(np.float32)
            nbr_peeked = np.where(
                nbrs >= 0, (team.peeked_cells[b_idx[:, None], safe_nbrs] > 0).astype(np.float32), 0.0
            )
            nbr_dist = (self.graph.neighbor_dist[c_self] / 500.0).astype(np.float32)
            nbr_block = np.concatenate([valid_n, nbr_delta, nbr_peeked, nbr_dist], axis=1)

            c_tm = team.cell[:, tm]
            tm_rel = (self.norm_centroids[c_tm] - own_pos) * 0.5
            tm_mode_oh = np.eye(3, dtype=np.float32)[team.mode[:, tm]]
            tm_hp = (team.hp[:, tm] / 100.0).astype(np.float32)
            tm_alive = (team.hp[:, tm] > 0.0).astype(np.float32)
            tm_tgt = on_target_map[b_idx, c_tm].astype(np.float32)
            tm_block = np.column_stack([tm_alive, tm_hp, tm_rel, tm_mode_oh, tm_tgt])

            vis_block = np.zeros((B, 18), dtype=np.float32)
            for b in range(B):
                vis_opps = [j for j in range(2) if team_sees_j[b, j]]
                if len(vis_opps) == 2 and opp.cell[b, vis_opps[1]] < opp.cell[b, vis_opps[0]]:
                    vis_opps = [vis_opps[1], vis_opps[0]]
                for slot_i, j in enumerate(vis_opps):
                    co = int(opp.cell[b, j])
                    cs = int(c_self[b])
                    off = slot_i * 9
                    vis_block[b, off] = 1.0
                    vis_block[b, off + 1 : off + 4] = (self.norm_centroids[co] - own_pos[b]) * 0.5
                    vis_block[b, off + 4] = float(self.graph.dist[cs, co]) / 3500.0
                    vis_block[b, off + 5 + int(opp.mode[b, j])] = 1.0
                    vis_block[b, off + 8] = 1.0 if opp_sees_team[b, j, a] else 0.0

            obs[:, a, : self.tactical_dim] = np.concatenate(
                [own_block, nbr_block, tm_block, vis_block], axis=1
            )
            off_s = self.tactical_dim
            obs[:, a, off_s : off_s + N] = team.last_seen
            obs[:, a, off_s + N : off_s + 2 * N] = tvis_union
            obs[:, a, off_s + 2 * N : off_s + 3 * N] = hmm_feat
        return obs

    def _build_team_oracle_obs(self, ally: TeamArrays, enemy: TeamArrays, swap_bomb_meta: bool) -> np.ndarray:
        B = self.num_envs
        step_frac = (self.step_count / float(self.max_steps)).astype(np.float32)[:, None]
        plant_frac = np.where(
            self.bomb_planted, 1.0, self.atk_site_ticks / float(self.plant_ticks)
        ).astype(np.float32)[:, None]
        defuse_frac = np.where(
            self.bomb_planted, self.def_defuse_ticks / float(self.defuse_ticks), 0.0
        ).astype(np.float32)[:, None]
        fuse_frac = np.where(
            self.bomb_planted, self.bomb_fuse_left / float(self.fuse_ticks), 0.0
        ).astype(np.float32)[:, None]
        bomb_f = self.bomb_planted.astype(np.float32)[:, None]
        planted_on_a = np.array(
            [1.0 if (self.bomb_planted[b] and int(self.planted_cell[b]) in self.site_a_set) else 0.0 for b in range(B)],
            dtype=np.float32,
        )[:, None]
        any_site = np.any(self.graph.is_site[ally.cell] & (ally.hp > 0.0), axis=1).astype(np.float32)[:, None]
        dry_f = (ally.ep_dry_deaths / 2.0).astype(np.float32)[:, None]

        parts = [
            step_frac,
            defuse_frac if swap_bomb_meta else plant_frac,
            dry_f,
            any_site,
            bomb_f,
            fuse_frac,
            plant_frac if swap_bomb_meta else defuse_frac,
            planted_on_a,
        ]
        for team in (ally, enemy):
            for i in range(2):
                ci = team.cell[:, i]
                parts.extend(
                    [
                        self.norm_centroids[ci],
                        self.facing_vecs[ci, team.facing[:, i]],
                        (team.hp[:, i] / 100.0)[:, None],
                        (team.hp[:, i] > 0.0).astype(np.float32)[:, None],
                        (team.mode[:, i] / 2.0).astype(np.float32)[:, None],
                    ]
                )
        return np.concatenate(parts, axis=1).astype(np.float32)

    def _build_obs(self) -> dict[str, np.ndarray]:
        atk_vis, def_vis, atk_sees_def, def_sees_atk = self._compute_visibility()
        return {
            "actor_obs": self._build_team_actor_obs(
                self.atk_team, self.def_team, atk_vis, atk_sees_def, def_sees_atk, role_is_def=0.0
            ),
            "oracle_obs": self._build_team_oracle_obs(self.atk_team, self.def_team, swap_bomb_meta=False),
            "action_mask": self.get_action_masks(),
            "def_actor_obs": self._build_team_actor_obs(
                self.def_team, self.atk_team, def_vis, def_sees_atk, atk_sees_def, role_is_def=1.0
            ),
            "def_oracle_obs": self._build_team_oracle_obs(self.def_team, self.atk_team, swap_bomb_meta=True),
            "def_action_mask": self.get_def_action_masks(),
        }
