"""Baseline attacker policies (strictly partial-observation, no hidden truth)."""

from __future__ import annotations

import numpy as np

from mirage_pomdp.env import MODE_HOLDING, MODE_MOVING, MODE_PEEKING, MirageTacticalEnv


class RandomValidPolicy:
    """Uniformly samples a valid action from action_mask."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def reset_episode(self, env: MirageTacticalEnv) -> None:
        pass

    def act(self, env: MirageTacticalEnv, obs: dict[str, np.ndarray]) -> np.ndarray:
        masks = obs["action_mask"]  # [B, 2, A]
        noise = self.rng.random(masks.shape, dtype=np.float32)
        noise[~masks] = -1.0
        return np.argmax(noise, axis=-1).astype(np.int32)


class ShortestPathRushPolicy:
    """Trivial Rush baseline: moves along shortest path to site without peeking."""

    def __init__(self, seed: int = 0, commit_same_site: bool = True) -> None:
        self.rng = np.random.default_rng(seed)
        self.commit_same_site = commit_same_site
        self.target_site: np.ndarray | None = None

    def reset_episode(self, env: MirageTacticalEnv) -> None:
        B = env.num_envs
        graph = env.graph
        # Pick nearest site to attacker 0 (or split) at spawn
        self.target_site = graph.nearest_site_cell[env.atk_cell[:, 0]].copy()

    def act(self, env: MirageTacticalEnv, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self.target_site is None or len(self.target_site) != env.num_envs:
            self.reset_episode(env)
        assert self.target_site is not None

        graph = env.graph
        M = env.max_deg
        c = env.atk_cell  # [B, 2]
        on_site = graph.is_site[c]
        tgt = (
            np.repeat(self.target_site[:, None], 2, axis=1)
            if self.commit_same_site
            else graph.nearest_site_cell[c]
        )
        k = np.maximum(graph.next_hop_k[c, tgt], 0)
        actions = np.where(
            (env.atk_hp <= 0.0) | on_site,
            MODE_HOLDING * M,
            MODE_MOVING * M + k,
        ).astype(np.int32)
        return actions


class GoodScriptedAttackerPolicy:
    """Hand-coded tactical attacker ceiling using peek_k, trades, and site holds.

    Behavior:
      1. Coordinates both attackers toward the same target site (nearest to spawn).
      2. When a defender is legally visible in actor_obs, stops advancing and takes
         a steady HOLDING / PEEKING duel toward that defender.
      3. When moving toward site, checks whether the next hop cell is already cleared
         in the team's peek memory (atk_peeked_cells) or near safe spawn; if un-cleared
         and within contested range (dist_to_nearest_site <= 2100), executes peek_k first.
      4. Once on site, holds facing the highest-threat direction to complete the plant.
    """

    def __init__(self, peek_range_units: float = 2100.0) -> None:
        self.peek_range_units = float(peek_range_units)
        self.target_site: np.ndarray | None = None

    def reset_episode(self, env: MirageTacticalEnv) -> None:
        self.target_site = env.graph.nearest_site_cell[env.atk_cell[:, 0]].copy()

    def act(self, env: MirageTacticalEnv, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self.target_site is None or len(self.target_site) != env.num_envs:
            self.reset_episode(env)
        assert self.target_site is not None

        B = env.num_envs
        graph = env.graph
        graph = env.graph
        M = env.max_deg
        actions = np.zeros((B, 2), dtype=np.int32)

        # Extract legally visible enemy cells from actor_obs/team visibility (no hidden truth)
        _, _, atk_sees_def, _ = env._compute_visibility()
        team_sees_d = atk_sees_def[:, 0, :] | atk_sees_def[:, 1, :]  # [B, 2]

        for b in range(B):
            vis_enemy_cells = [
                int(env.def_cell[b, d])
                for d in range(2)
                if team_sees_d[b, d] and env.def_hp[b, d] > 0.0
            ]
            for a in range(2):
                if env.atk_hp[b, a] <= 0.0:
                    actions[b, a] = MODE_HOLDING * M
                    continue
                c = int(env.atk_cell[b, a])

                # 1. If any defender is legally visible in team LOS:
                if vis_enemy_cells:
                    # Pick closest visible enemy
                    tgt_enemy = min(vis_enemy_cells, key=lambda ec: float(graph.dist[c, ec]))
                    if graph.vis_static[c, tgt_enemy]:
                        k_face = graph.find_facing_k(c, tgt_enemy)
                        # Direct duel: HOLDING gives highest accuracy/TTK advantage
                        actions[b, a] = MODE_HOLDING * M + k_face
                        continue
                    # Teammate sees enemy around corner; advance/peek toward them if close
                    k_path = int(graph.next_hop_k[c, tgt_enemy])
                    if k_path >= 0:
                        nxt = int(graph.neighbors[c, k_path])
                        if env.atk_peeked_cells[b, nxt] <= 1:
                            actions[b, a] = MODE_PEEKING * M + k_path
                        else:
                            actions[b, a] = MODE_MOVING * M + k_path
                        continue

                # 2. If already standing on a site cell, hold angle to finish 3-tick plant
                if graph.is_site[c]:
                    k_hold = int(env.atk_facing[b, a])
                    actions[b, a] = MODE_HOLDING * M + min(k_hold, max(int(graph.deg[c]) - 1, 0))
                    continue

                # 3. Advance along shortest path to target site, peeking un-cleared hops
                tgt = int(self.target_site[b])
                k = int(graph.next_hop_k[c, tgt])
                if k < 0:
                    actions[b, a] = MODE_HOLDING * M
                    continue
                nxt = int(graph.neighbors[c, k])
                in_contested = float(graph.dist_to_nearest_site[nxt]) <= self.peek_range_units
                # Leave >= 4 ticks buffer at end of clock to plant instead of stalling
                urgent = int(env.step_count[b]) >= (env.max_steps - 14)

                if in_contested and not urgent and env.atk_peeked_cells[b, nxt] <= 1:
                    actions[b, a] = MODE_PEEKING * M + k
                else:
                    actions[b, a] = MODE_MOVING * M + k

        return actions
