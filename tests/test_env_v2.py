"""Unit tests for MirageTacticalEnvV2 (simultaneous step, post-plant defuse, symmetric obs)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from mirage_pomdp.configs import load_config_pool
from mirage_pomdp.env import MODE_HOLDING, MODE_MOVING, MODE_PEEKING
from mirage_pomdp.env_v2 import ENV_V2_VERSION, MirageTacticalEnvV2
from mirage_pomdp.graph import MirageGraph


def _load_v2(num_envs: int = 4, bot: str = "camper") -> MirageTacticalEnvV2:
    root = Path(__file__).resolve().parents[1]
    g = MirageGraph.load(root / "data" / "mirage_graph.json")
    cfgs = load_config_pool(root / "configs" / "calib_configs.json")
    return MirageTacticalEnvV2(g, cfgs, num_envs=num_envs, bot_archetype=bot, auto_reset=False, seed=42)


def test_v2_obs_dimensions_and_zero_cross_team_leakage() -> None:
    env = _load_v2(num_envs=2)
    obs, _ = env.reset()
    assert ENV_V2_VERSION == "v0.2.1"
    assert obs["actor_obs"].shape == (2, 2, 579)
    assert obs["def_actor_obs"].shape == (2, 2, 579)
    assert obs["oracle_obs"].shape == (2, 40)
    assert obs["def_oracle_obs"].shape == (2, 40)
    assert obs["action_mask"].shape == (2, 2, 36)
    assert obs["def_action_mask"].shape == (2, 2, 36)

    # Role flag differs cleanly: 0.0 for atk, 1.0 for def (index 14 in own_block)
    assert np.all(obs["actor_obs"][:, :, 14] == 0.0)
    assert np.all(obs["def_actor_obs"][:, :, 14] == 1.0)

    # Corrupt atk private peek memory & verify def_actor_obs is 100% unaffected
    before = obs["def_actor_obs"].copy()
    env.atk_peeked_cells[:] = 5
    env.last_seen[:] = 0.99
    after = env._build_obs()["def_actor_obs"]
    assert np.allclose(before, after)


def test_post_plant_continues_past_max_steps_and_if_atk_die() -> None:
    env = _load_v2(num_envs=1)
    env.reset()
    g = env.graph
    site_c = [c for c in g.site_cells if c in g.site_a_cells][0]
    far_def = [c for c in g.site_cells if c in g.site_b_cells][0]

    # Put attacker 0 on site_c at step max_steps - 2; far defender on opposite site
    env.step_count[0] = env.max_steps - 2
    env.atk_cell[0, 0] = site_c
    env.atk_cell[0, 1] = site_c
    env.def_cell[0, 0] = far_def
    env.def_cell[0, 1] = far_def
    env.atk_hp[0] = 100.0
    env.def_hp[0] = 100.0

    hold = np.full((1, 2), MODE_HOLDING * env.max_deg, dtype=np.int32)
    # 3 hold ticks trigger plant AFTER max_steps was reached!
    for _ in range(3):
        _, _, term, trunc, info = env.step(hold, def_actions=hold)
    assert bool(info["bomb_planted"][0]) is True
    assert env.step_count[0] > env.max_steps
    assert not term[0] and not trunc[0]

    # Kill both attackers post-plant -> round MUST NOT terminate yet
    env.atk_hp[0] = 0.0
    _, _, term, trunc, _ = env.step(hold, def_actions=hold)
    assert not term[0] and not trunc[0]

    # Move defender onto site_c and peek (must NOT defuse while peeking), then hold defuse_ticks
    env.def_cell[0, 0] = site_c
    peek_act = np.array([[MODE_PEEKING * env.max_deg, MODE_HOLDING * env.max_deg]], dtype=np.int32)
    env.step(hold, def_actions=peek_act)
    # Wait until only def0 is on bomb & peeking -> should reset defuse
    env.def_defuse_ticks[0] = 2
    env.step(hold, def_actions=peek_act)
    assert env.def_defuse_ticks[0] == 0

    for _ in range(env.defuse_ticks):
        _, atk_rew, term, _, info = env.step(hold, def_actions=hold)
    assert bool(info["defused"][0]) is True
    assert bool(info["defender_win"][0]) is True
    assert term[0] and atk_rew[0] == -1.0


def test_post_plant_halfway_defuse_checkpoint() -> None:
    env = _load_v2(num_envs=1)
    env.reset()
    g = env.graph
    site_c = [c for c in g.site_cells if c in g.site_a_cells][0]
    env.atk_cell[0] = site_c
    env.def_cell[0] = site_c
    env.atk_hp[0] = 0.0
    env.bomb_planted[0] = True
    env.planted_cell[0] = site_c
    env.bomb_fuse_left[0] = 20

    hold = np.full((1, 2), MODE_HOLDING * env.max_deg, dtype=np.int32)
    peek = np.full((1, 2), MODE_PEEKING * env.max_deg, dtype=np.int32)
    half = env.defuse_ticks // 2
    for _ in range(half):
        env.step(hold, def_actions=hold)
    assert env.def_half_defused[0] and env.def_defuse_ticks[0] == half
    # Interrupting with PEEKING preserves halfway checkpoint
    env.step(hold, def_actions=peek)
    assert env.def_defuse_ticks[0] == half
    for _ in range(env.defuse_ticks - half):
        _, _, term, _, info = env.step(hold, def_actions=hold)
    assert bool(info["defused"][0]) and bool(term[0])


def test_post_plant_fuse_detonation_gives_attacker_win() -> None:
    env = _load_v2(num_envs=1)
    env.reset()
    g = env.graph
    site_c = [c for c in g.site_cells if c in g.site_a_cells][0]
    far_def = [c for c in g.site_cells if c in g.site_b_cells][0]
    env.atk_cell[0] = site_c
    env.def_cell[0] = far_def
    hold = np.full((1, 2), MODE_HOLDING * env.max_deg, dtype=np.int32)

    for _ in range(env.plant_ticks):
        env.step(hold, def_actions=hold)
    assert env.bomb_planted[0]

    won = False
    for _ in range(env.fuse_ticks + 2):
        _, atk_rew, term, _, info = env.step(hold, def_actions=hold)
        if term[0]:
            won = bool(info["attacker_win"][0]) and bool(info["fuse_detonated"][0])
            assert atk_rew[0] == 1.0
            assert info["def_reward"][0] == -1.0
            break
    assert won


def test_scripted_def_actions_default_compatibility() -> None:
    env = _load_v2(num_envs=4, bot="patrol_and_peek")
    obs, _ = env.reset()
    for _ in range(10):
        # Sample valid masked attacker actions
        masks = obs["action_mask"]
        acts = np.zeros((4, 2), dtype=np.int32)
        for b in range(4):
            for a in range(2):
                acts[b, a] = int(np.where(masks[b, a])[0][0])
        obs, rew, term, trunc, info = env.step(acts)
        assert obs["actor_obs"].shape == (4, 2, 579)
        assert rew.shape == (4,)
        assert "def_reward" in info
        if np.any(term | trunc):
            break
