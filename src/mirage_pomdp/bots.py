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

        # In post-plant envs (env-v0.2+), defend the planted bomb by watching best_look or
        # legally visible enemies in direct LOS (still zero peeking).
        bomb_planted = getattr(env, "bomb_planted", None)
        if bomb_planted is not None and np.any(bomb_planted):
            _, _, atk_sees_def, _ = env._compute_visibility()
            team_sees_d = atk_sees_def[:, 0, :] | atk_sees_def[:, 1, :]
            for b in np.where(bomb_planted)[0]:
                vis_enemies = [
                    int(env.def_cell[b, d])
                    for d in range(2)
                    if team_sees_d[b, d] and env.def_hp[b, d] > 0.0
                ]
                for a in range(2):
                    if env.atk_hp[b, a] <= 0.0:
                        continue
                    ca = int(env.atk_cell[b, a])
                    if vis_enemies:
                        ec = min(vis_enemies, key=lambda x: float(graph.dist[ca, x]))
                        if graph.vis_static[ca, ec]:
                            actions[b, a] = MODE_HOLDING * M + graph.find_facing_k(ca, ec)
                            continue
                    if on_site[b, a]:
                        actions[b, a] = MODE_HOLDING * M + int(env.best_look_facing[ca])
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


class OracleScriptedAttackerPolicy:
    """Omniscient scripted attacker ceiling (for the calibration information check).

    Uses true defender positions to:
      1. Attack the less-guarded bombsite (fewer nearby defenders / longer rotation).
      2. Skip peeking empty rooms; peek ONLY when the next cell or its forward cone
         actually intersects a living defender's held sightline or position.
      3. Hold and trade whenever an alive defender is in direct LOS.
    """

    def __init__(self) -> None:
        self.target_site: np.ndarray | None = None

    def reset_episode(self, env: MirageTacticalEnv) -> None:
        B = env.num_envs
        g = env.graph
        # Pick core plant site (A vs B) with fewer defenders guarding it
        a_rep = g.site_cells[0]
        b_rep = g.site_cells[-1]
        for c in g.site_cells:
            if c in g.site_a_cells:
                a_rep = c
                break
        for c in g.site_cells:
            if c in g.site_b_cells:
                b_rep = c
                break

        tgts = np.zeros(B, dtype=np.int32)
        for b in range(B):
            def_cells = [int(env.def_cell[b, d]) for d in range(2) if env.def_hp[b, d] > 0.0]
            a_cands = [c for c in g.site_cells if c in g.site_a_cells]
            b_cands = [c for c in g.site_cells if c in g.site_b_cells]
            best_a = min(a_cands, key=lambda s: float(g.dist[int(env.atk_cell[b, 0]), s]))
            best_b = min(b_cands, key=lambda s: float(g.dist[int(env.atk_cell[b, 0]), s]))
            guard_a = sum(1 for dc in def_cells if g.dist[dc, best_a] < 1000.0)
            guard_b = sum(1 for dc in def_cells if g.dist[dc, best_b] < 1000.0)
            if guard_a < guard_b:
                tgts[b] = best_a
            elif guard_b < guard_a:
                tgts[b] = best_b
            else:
                da = float(g.dist[int(env.atk_cell[b, 0]), best_a])
                db = float(g.dist[int(env.atk_cell[b, 0]), best_b])
                tgts[b] = best_a if da <= db else best_b
        self.target_site = tgts

    def act(self, env: MirageTacticalEnv, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self.target_site is None or len(self.target_site) != env.num_envs:
            self.reset_episode(env)
        assert self.target_site is not None

        B = env.num_envs
        g = env.graph
        M = env.max_deg
        actions = np.zeros((B, 2), dtype=np.int32)

        for b in range(B):
            alive_defs = [d for d in range(2) if env.def_hp[b, d] > 0.0]
            # True defender sightline mask across living defenders
            held_mask = np.zeros(g.num_cells, dtype=bool)
            for d in alive_defs:
                dc = int(env.def_cell[b, d])
                df = int(env.def_facing[b, d])
                held_mask |= g.vis_fov[dc, df]
                held_mask[dc] = True

            for a in range(2):
                if env.atk_hp[b, a] <= 0.0:
                    actions[b, a] = MODE_HOLDING * M
                    continue
                c = int(env.atk_cell[b, a])

                # 1. If in direct vis_static LOS of a living defender, hold & shoot
                los_defs = [
                    int(env.def_cell[b, d])
                    for d in alive_defs
                    if g.vis_static[c, int(env.def_cell[b, d])]
                ]
                if los_defs:
                    tgt_d = min(los_defs, key=lambda dc: float(g.dist[c, dc]))
                    actions[b, a] = MODE_HOLDING * M + g.find_facing_k(c, tgt_d)
                    continue

                # 2. If on site, hold toward closest living defender
                if g.is_site[c]:
                    if alive_defs:
                        tgt_d = min(
                            (int(env.def_cell[b, d]) for d in alive_defs),
                            key=lambda dc: float(g.dist[c, dc]),
                        )
                        actions[b, a] = MODE_HOLDING * M + g.find_facing_k(c, tgt_d)
                    else:
                        actions[b, a] = MODE_HOLDING * M
                    continue

                # 3. Sprint cleanly through empty cells; peek ONLY if next cell is held
                tgt = int(self.target_site[b])
                k = int(g.next_hop_k[c, tgt])
                if k < 0:
                    actions[b, a] = MODE_HOLDING * M
                    continue
                nxt = int(g.neighbors[c, k])
                urgent = int(env.step_count[b]) >= (env.max_steps - 10)
                if held_mask[nxt] and (env.atk_peeked_cells[b, nxt] <= 1) and not urgent:
                    actions[b, a] = MODE_PEEKING * M + k
                else:
                    actions[b, a] = MODE_MOVING * M + k

        return actions
