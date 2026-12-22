"""Phase-2 anchored fictitious self-play league trainer & GATE_PHASE2 evaluator (env-v0.2.0)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate_baselines import EVAL_SEEDS, two_way_bootstrap_ci
from mirage_pomdp.bots import (
    GoodScriptedAttackerPolicy,
    RandomValidPolicy,
    ShortestPathRushPolicy,
)
from mirage_pomdp.configs import ScenarioConfig, load_config_pool
from mirage_pomdp.env_v2 import ENV_V2_VERSION, MirageTacticalEnvV2
from mirage_pomdp.graph import MirageGraph
from mirage_pomdp.ppo import MaskedMLPActorCritic

TRAIN_SEEDS = [11, 22, 33, 44, 55]
TUNE_SEEDS = [1001, 1002, 1003, 1004, 1005]


def get_git_commit(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


@dataclass
class Phase2Hyperparams:
    lr: float = 4e-4
    ent_coef: float = 0.015
    ent_coef_end: float = 0.001
    vf_coef: float = 0.5
    clip_coef: float = 0.2
    gamma: float = 0.99
    def_gamma: float = 0.999
    gae_lambda: float = 0.95
    update_epochs: int = 4
    num_minibatches: int = 4
    rollout_steps: int = 64
    num_envs: int = 32
    hidden_dim: int = 256
    max_grad_norm: float = 0.5
    total_timesteps: int = 400_000
    retake_pretrain_steps: int = 192_000
    def_steps_mult: float = 1.25
    warm_start_gen2: bool = True
    eval_deterministic: bool = False


def build_v2_model(
    graph: MirageGraph,
    ref_env: MirageTacticalEnvV2,
    hidden_dim: int,
    oracle_actor: bool = False,
) -> MaskedMLPActorCritic:
    own_slice_dim = 18 + 4 * ref_env.max_deg
    return MaskedMLPActorCritic(
        actor_dim=ref_env.actor_obs_dim,
        oracle_dim=ref_env.oracle_obs_dim,
        num_actions=ref_env.num_actions,
        hidden_dim=hidden_dim,
        oracle_actor=oracle_actor,
        own_slice_dim=own_slice_dim,
        tactical_dim=ref_env.tactical_dim,
        enemy_offsets=(24, 32),
        norm_centroids=ref_env.norm_centroids if oracle_actor else None,
        facing_vecs=ref_env.facing_vecs if oracle_actor else None,
        vis_fov=graph.vis_fov if oracle_actor else None,
        neighbors=graph.neighbors if oracle_actor else None,
        dist_mat=graph.dist if oracle_actor else None,
    )


class LeagueBatchEnv:
    """Combines sub-environments for anchored attacker or defender PPO training in env-v0.2.1."""

    def __init__(
        self,
        graph: MirageGraph,
        configs: list[ScenarioConfig],
        role: str,
        seed: int,
        opp_models: dict[str, nn.Module] | None = None,
        device: torch.device | None = None,
        deterministic_opp: bool = False,
    ) -> None:
        assert role in ("atk_gen0", "def_pretrain", "def_gen1", "atk_gen2", "def_gen3")
        self.graph = graph
        self.role = role
        self.opp_models = opp_models or {}
        self.device = device or torch.device("cpu")
        self.deterministic_opp = deterministic_opp
        self._drill_rng = np.random.default_rng(seed + 777)
        for m in self.opp_models.values():
            m.eval()

        self.specs: list[tuple[str, MirageTacticalEnvV2, object | None, float]] = []
        if role == "atk_gen0":
            self.specs.append(
                ("camper", MirageTacticalEnvV2(graph, configs, 16, "camper", auto_reset=True, seed=seed), None, 0.0)
            )
            self.specs.append(
                ("patrol", MirageTacticalEnvV2(graph, configs, 16, "patrol_and_peek", auto_reset=True, seed=seed + 10_000), None, 0.0)
            )
        elif role == "def_pretrain":
            self.specs.append(
                ("retake", MirageTacticalEnvV2(graph, configs, 32, "camper", auto_reset=True, seed=seed), GoodScriptedAttackerPolicy(), 0.5)
            )
        elif role == "def_gen1":
            # Full-round defense + retake retention drill (train_configs only)
            self.specs.append(
                ("gen0", MirageTacticalEnvV2(graph, configs, 8, "camper", auto_reset=True, seed=seed), None, 0.0)
            )
            self.specs.append(
                ("rush", MirageTacticalEnvV2(graph, configs, 8, "camper", auto_reset=True, seed=seed + 10_000), ShortestPathRushPolicy(seed=seed + 1), 0.0)
            )
            self.specs.append(
                ("good", MirageTacticalEnvV2(graph, configs, 10, "camper", auto_reset=True, seed=seed + 20_000), GoodScriptedAttackerPolicy(), 0.0)
            )
            self.specs.append(
                ("retake", MirageTacticalEnvV2(graph, configs, 6, "camper", auto_reset=True, seed=seed + 30_000), GoodScriptedAttackerPolicy(), 0.75)
            )
        elif role == "atk_gen2":
            # 50% Gen-1 Def + 25% Camper + 25% Patrol (aggressive_rusher strictly excluded)
            self.specs.append(
                ("def1", MirageTacticalEnvV2(graph, configs, 16, "camper", auto_reset=True, seed=seed), None, 0.0)
            )
            self.specs.append(
                ("camper", MirageTacticalEnvV2(graph, configs, 8, "camper", auto_reset=True, seed=seed + 10_000), None, 0.0)
            )
            self.specs.append(
                ("patrol", MirageTacticalEnvV2(graph, configs, 8, "patrol_and_peek", auto_reset=True, seed=seed + 20_000), None, 0.0)
            )
        else:  # def_gen3 (PFSP league best response vs Gen2 + Gen0 + Good + Rush + Retake retention)
            self.specs.append(
                ("gen2", MirageTacticalEnvV2(graph, configs, 10, "camper", auto_reset=True, seed=seed), None, 0.0)
            )
            self.specs.append(
                ("gen0", MirageTacticalEnvV2(graph, configs, 6, "camper", auto_reset=True, seed=seed + 10_000), None, 0.0)
            )
            self.specs.append(
                ("good", MirageTacticalEnvV2(graph, configs, 8, "camper", auto_reset=True, seed=seed + 20_000), GoodScriptedAttackerPolicy(), 0.0)
            )
            self.specs.append(
                ("rush", MirageTacticalEnvV2(graph, configs, 4, "camper", auto_reset=True, seed=seed + 30_000), ShortestPathRushPolicy(seed=seed + 2), 0.0)
            )
            self.specs.append(
                ("retake", MirageTacticalEnvV2(graph, configs, 4, "camper", auto_reset=True, seed=seed + 40_000), GoodScriptedAttackerPolicy(), 0.75)
            )

        self.ref_env = self.specs[0][1]
        self.num_envs = sum(e.num_envs for _, e, _, _ in self.specs)
        self.actor_obs_dim = self.ref_env.actor_obs_dim
        self.oracle_obs_dim = self.ref_env.oracle_obs_dim
        self.num_actions = self.ref_env.num_actions
        self.max_deg = self.ref_env.max_deg
        self._last_sub_obs: list[dict[str, np.ndarray]] = []

    def _setup_retake_drill(self, e: MirageTacticalEnvV2, idx: np.ndarray, live_frac: float) -> None:
        cutoff = int(round(e.num_envs * (1.0 - live_frac)))
        for b in idx:
            sc = int(self._drill_rng.choice(self.graph.site_cells))
            e.bomb_planted[b] = True
            e.planted_cell[b] = sc
            e.bomb_fuse_left[b] = e.fuse_ticks
            e.def_defuse_ticks[b] = 0
            e.def_half_defused[b] = False
            e.atk_cell[b] = sc
            if b < cutoff:
                e.atk_hp[b] = 0.0
            else:
                e.atk_hp[b, 0] = 100.0
                e.atk_hp[b, 1] = 0.0
            e.def_hp[b] = 100.0
            cands = np.where((self.graph.dist[sc] > 400.0) & (self.graph.dist[sc] < 3600.0))[0]
            e.def_cell[b, 0] = int(self._drill_rng.choice(cands))
            e.def_cell[b, 1] = int(self._drill_rng.choice(cands))
            e.prev_def_potential[b] = e._compute_def_potential()[b]

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        self._last_sub_obs = []
        for idx, (kind, e, pol, live_f) in enumerate(self.specs):
            o, _ = e.reset(seed=(seed + idx * 10_000) if seed is not None else None)
            if kind == "retake":
                self._setup_retake_drill(e, np.arange(e.num_envs), live_f)
                o = e._build_obs()
            if pol is not None and hasattr(pol, "reset_episode"):
                pol.reset_episode(e)
            self._last_sub_obs.append(o)
        return self._pack_learner_obs()

    def _pack_learner_obs(self) -> dict[str, np.ndarray]:
        is_def = self.role in ("def_pretrain", "def_gen1", "def_gen3")
        ak = "def_actor_obs" if is_def else "actor_obs"
        ok = "def_oracle_obs" if is_def else "oracle_obs"
        mk = "def_action_mask" if is_def else "action_mask"
        return {
            "actor_obs": np.concatenate([o[ak] for o in self._last_sub_obs], axis=0),
            "oracle_obs": np.concatenate([o[ok] for o in self._last_sub_obs], axis=0),
            "action_mask": np.concatenate([o[mk] for o in self._last_sub_obs], axis=0),
        }

    def alive_mask(self) -> np.ndarray:
        if self.role in ("def_pretrain", "def_gen1", "def_gen3"):
            return np.concatenate([e.def_hp > 0.0 for _, e, _, _ in self.specs], axis=0)
        return np.concatenate([e.atk_hp > 0.0 for _, e, _, _ in self.specs], axis=0)

    def step(self, learner_actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        new_sub_obs: list[dict[str, np.ndarray]] = []
        rews, dones, wins = [], [], []
        offset = 0

        for idx, (kind, e, pol, live_f) in enumerate(self.specs):
            n = e.num_envs
            act_slice = learner_actions[offset : offset + n]
            offset += n
            prev_o = self._last_sub_obs[idx]

            if self.role == "atk_gen0":
                o, r, tm, tr, info = e.step(act_slice)
                done = tm | tr
                win = info["attacker_win"]
            elif self.role in ("def_pretrain", "def_gen1", "def_gen3"):
                if kind in self.opp_models:
                    opp_m = self.opp_models[kind]
                    with torch.no_grad():
                        opp_a, _, _, _, _ = opp_m.get_action_and_value(
                            torch.as_tensor(prev_o["actor_obs"], device=self.device),
                            torch.as_tensor(prev_o["oracle_obs"], device=self.device),
                            torch.as_tensor(prev_o["action_mask"], device=self.device),
                            deterministic=self.deterministic_opp,
                        )
                    atk_a = opp_a.cpu().numpy()
                else:
                    atk_a = pol.act(e, prev_o)
                o, _, tm, tr, info = e.step(atk_a, def_actions=act_slice)
                done = tm | tr
                r = info["def_reward"]
                win = info["defender_win"]
                if kind == "retake" and np.any(done):
                    idx_d = np.where(done)[0]
                    self._setup_retake_drill(e, idx_d, live_f)
                    o = e._build_obs()
                    if pol is not None:
                        pol.target_site[idx_d] = e.atk_cell[idx_d, 0]
                elif pol is not None and np.any(done):
                    idx_d = np.where(done)[0]
                    pol.target_site[idx_d] = self.graph.nearest_site_cell[e.atk_cell[idx_d, 0]]
            else:
                if kind in self.opp_models:
                    opp_m = self.opp_models[kind]
                    with torch.no_grad():
                        opp_a, _, _, _, _ = opp_m.get_action_and_value(
                            torch.as_tensor(prev_o["def_actor_obs"], device=self.device),
                            torch.as_tensor(prev_o["def_oracle_obs"], device=self.device),
                            torch.as_tensor(prev_o["def_action_mask"], device=self.device),
                            deterministic=self.deterministic_opp,
                        )
                    o, r, tm, tr, info = e.step(act_slice, def_actions=opp_a.cpu().numpy())
                else:
                    o, r, tm, tr, info = e.step(act_slice)
                done = tm | tr
                win = info["attacker_win"]

            new_sub_obs.append(o)
            rews.append(r)
            dones.append(done)
            wins.append(win)

        self._last_sub_obs = new_sub_obs
        return (
            self._pack_learner_obs(),
            np.concatenate(rews, axis=0),
            np.concatenate(dones, axis=0),
            np.concatenate(wins, axis=0),
        )


def train_league_agent(
    graph: MirageGraph,
    configs: list[ScenarioConfig],
    role: str,
    hp: Phase2Hyperparams,
    seed: int,
    device: torch.device,
    oracle_actor: bool = False,
    opp_models: dict[str, nn.Module] | None = None,
    init_state_dict: dict | None = None,
    timesteps_override: int | None = None,
) -> tuple[MaskedMLPActorCritic, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    self_is_def = role.startswith("def_")
    env = LeagueBatchEnv(
        graph=graph,
        configs=configs,
        role=role,
        seed=seed,
        opp_models=opp_models,
        device=device,
        deterministic_opp=hp.eval_deterministic,
    )
    model = build_v2_model(graph, env.ref_env, hp.hidden_dim, oracle_actor=oracle_actor).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr, eps=1e-5)

    T, B = hp.rollout_steps, env.num_envs
    tot_steps = timesteps_override if timesteps_override is not None else hp.total_timesteps
    num_updates = max(1, tot_steps // (T * B))
    obs = env.reset(seed=seed)
    next_done = np.zeros(B, dtype=np.float32)

    b_actor = torch.zeros((T, B, 2, env.actor_obs_dim), dtype=torch.float32, device=device)
    b_oracle = torch.zeros((T, B, env.oracle_obs_dim), dtype=torch.float32, device=device)
    b_masks = torch.zeros((T, B, 2, env.num_actions), dtype=torch.bool, device=device)
    b_alive = torch.zeros((T, B, 2), dtype=torch.float32, device=device)
    b_actions = torch.zeros((T, B, 2), dtype=torch.long, device=device)
    b_logprobs = torch.zeros((T, B, 2), dtype=torch.float32, device=device)
    b_rewards = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_dones = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_values = torch.zeros((T, B), dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    ep_wins_recent: list[float] = []
    curve: list[dict[str, float]] = []
    log_every = max(1, num_updates // 20)

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / float(num_updates)
        optimizer.param_groups[0]["lr"] = hp.lr * max(frac, 0.1)
        cur_ent_coef = hp.ent_coef_end + (hp.ent_coef - hp.ent_coef_end) * frac

        for step in range(T):
            b_dones[step] = torch.as_tensor(next_done, device=device)
            ao = torch.as_tensor(obs["actor_obs"], device=device)
            oo = torch.as_tensor(obs["oracle_obs"], device=device)
            am = torch.as_tensor(obs["action_mask"], device=device)
            b_actor[step] = ao
            b_oracle[step] = oo
            b_masks[step] = am
            b_alive[step] = torch.as_tensor(env.alive_mask().astype(np.float32), device=device)

            with torch.no_grad():
                act, logp, _, val, _ = model.get_action_and_value(ao, oo, am)
            b_actions[step] = act
            b_logprobs[step] = logp
            b_values[step] = val

            obs, rew, done, wins = env.step(act.cpu().numpy())
            b_rewards[step] = torch.as_tensor(rew, device=device)
            next_done = done.astype(np.float32)
            if np.any(done):
                ep_wins_recent.extend(wins[done].astype(np.float32).tolist())

        with torch.no_grad():
            next_val = model.get_value(torch.as_tensor(obs["oracle_obs"], device=device))
            advantages = torch.zeros((T, B), dtype=torch.float32, device=device)
            last_gae = torch.zeros(B, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                if t == T - 1:
                    next_nonterminal = 1.0 - torch.as_tensor(next_done, device=device)
                    next_values = next_val
                else:
                    next_nonterminal = 1.0 - b_dones[t + 1]
                    next_values = b_values[t + 1]
                delta = b_rewards[t] + (hp.def_gamma if self_is_def else hp.gamma) * next_values * next_nonterminal - b_values[t]
                last_gae = delta + (hp.def_gamma if self_is_def else hp.gamma) * hp.gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + b_values

        flat_actor = b_actor.reshape(T * B, 2, env.actor_obs_dim)
        flat_oracle = b_oracle.reshape(T * B, env.oracle_obs_dim)
        flat_masks = b_masks.reshape(T * B, 2, env.num_actions)
        flat_alive = b_alive.reshape(T * B, 2)
        flat_actions = b_actions.reshape(T * B, 2)
        flat_logprobs = b_logprobs.reshape(T * B, 2)
        flat_adv = advantages.reshape(T * B)
        flat_ret = returns.reshape(T * B)

        n_samples = T * B
        mb_size = max(1, n_samples // hp.num_minibatches)
        inds = np.arange(n_samples)
        for _ in range(hp.update_epochs):
            np.random.shuffle(inds)
            for start in range(0, n_samples, mb_size):
                mb = inds[start : start + mb_size]
                _, new_lp, ent, new_val, _ = model.get_action_and_value(
                    flat_actor[mb], flat_oracle[mb], flat_masks[mb], action=flat_actions[mb]
                )
                ratio = (new_lp - flat_logprobs[mb]).exp()
                mb_adv = flat_adv[mb]
                mb_adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                adv_exp = mb_adv_norm.unsqueeze(-1).expand_as(ratio)
                alive_m = flat_alive[mb]
                denom = alive_m.sum().clamp(min=1.0)

                pg1 = -adv_exp * ratio
                pg2 = -adv_exp * torch.clamp(ratio, 1.0 - hp.clip_coef, 1.0 + hp.clip_coef)
                pg_loss = (torch.max(pg1, pg2) * alive_m).sum() / denom
                ent_loss = (ent * alive_m).sum() / denom
                v_loss = 0.5 * ((new_val - flat_ret[mb]) ** 2).mean()
                loss = pg_loss - cur_ent_coef * ent_loss + hp.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), hp.max_grad_norm)
                optimizer.step()

        if update % log_every == 0 or update == num_updates:
            wr_now = float(np.mean(ep_wins_recent[-200:])) if ep_wins_recent else 0.0
            curve.append({"timesteps": float(update * T * B), "win_rate": wr_now})

    elapsed = time.perf_counter() - t0
    return model, {
        "train_sps": (num_updates * T * B) / max(elapsed, 1e-6),
        "tail_wr": float(np.mean(ep_wins_recent[-200:])) if ep_wins_recent else 0.0,
        "curve": curve,
    }


@torch.no_grad()
def eval_v2_matchup(
    graph: MirageGraph,
    configs: list[ScenarioConfig],
    atk_spec: str | nn.Module,
    def_spec: str | nn.Module,
    seeds: list[int],
    episodes_per_seed: int,
    device: torch.device,
    deterministic: bool = False,
) -> dict:
    n_cfgs, n_seeds = len(configs), len(seeds)
    atk_win_mat = np.zeros((n_seeds, n_cfgs), dtype=np.float64)
    cnt_mat = np.zeros((n_seeds, n_cfgs), dtype=np.int32)
    plants, defuses, detonations, dry_atk, dry_def, peeks_atk, steps_list = [], [], [], [], [], [], []
    batch = min(32, episodes_per_seed)
    bot_arch = def_spec if isinstance(def_spec, str) else "camper"

    if isinstance(atk_spec, nn.Module):
        atk_spec.eval()
    if isinstance(def_spec, nn.Module):
        def_spec.eval()

    for s_i, seed in enumerate(seeds):
        env = MirageTacticalEnvV2(
            graph=graph, configs=configs, num_envs=batch, bot_archetype=bot_arch, auto_reset=False, seed=seed
        )
        atk_pol = None
        if atk_spec == "random_valid":
            atk_pol = RandomValidPolicy(seed=seed)
        elif atk_spec == "shortest_path_rush":
            atk_pol = ShortestPathRushPolicy(seed=seed)
        elif atk_spec == "good_scripted":
            atk_pol = GoodScriptedAttackerPolicy()

        done_eps = 0
        while done_eps < episodes_per_seed:
            n_cur = min(batch, episodes_per_seed - done_eps)
            cfg_idx = np.array([(done_eps + j) % n_cfgs for j in range(batch)], dtype=np.int32)
            obs, _ = env.reset(config_indices=cfg_idx)
            if atk_pol is not None and hasattr(atk_pol, "reset_episode"):
                atk_pol.reset_episode(env)
            finished = np.zeros(batch, dtype=bool)
            for _ in range(env.max_steps + env.fuse_ticks + 5):
                if isinstance(atk_spec, nn.Module):
                    aa, _, _, _, _ = atk_spec.get_action_and_value(
                        torch.as_tensor(obs["actor_obs"], device=device),
                        torch.as_tensor(obs["oracle_obs"], device=device),
                        torch.as_tensor(obs["action_mask"], device=device),
                        deterministic=deterministic,
                    )
                    atk_act = aa.cpu().numpy()
                else:
                    atk_act = atk_pol.act(env, obs)

                if isinstance(def_spec, nn.Module):
                    da, _, _, _, _ = def_spec.get_action_and_value(
                        torch.as_tensor(obs["def_actor_obs"], device=device),
                        torch.as_tensor(obs["def_oracle_obs"], device=device),
                        torch.as_tensor(obs["def_action_mask"], device=device),
                        deterministic=deterministic,
                    )
                    def_act = da.cpu().numpy()
                else:
                    def_act = None

                obs, _, term, trunc, info = env.step(atk_act, def_actions=def_act)
                newly = (term | trunc) & (~finished)
                if np.any(newly):
                    for b in np.where(newly)[0]:
                        if b < n_cur:
                            c = int(info["env_cfg_idx"][b])
                            atk_win_mat[s_i, c] += float(info["attacker_win"][b])
                            cnt_mat[s_i, c] += 1
                            plants.append(float(info["bomb_planted"][b]))
                            defuses.append(float(info["defused"][b]))
                            detonations.append(float(info["fuse_detonated"][b]))
                            dry_atk.append(float(info["dry_peek_deaths"][b]))
                            dry_def.append(float(info["def_dry_deaths"][b]))
                            peeks_atk.append(float(info["ep_peeks"][b]))
                            steps_list.append(float(info["steps"][b]))
                    finished |= term | trunc
                if np.all(finished[:n_cur]):
                    break
            done_eps += n_cur

    wr_mat = atk_win_mat / np.maximum(cnt_mat, 1)
    atk_wr, lo, hi = two_way_bootstrap_ci(wr_mat)
    pl_r = float(np.mean(plants))
    df_r = float(np.mean(defuses))
    return {
        "atk_win_rate": atk_wr,
        "atk_ci95": [lo, hi],
        "def_win_rate": 1.0 - atk_wr,
        "def_ci95": [1.0 - hi, 1.0 - lo],
        "win_matrix": wr_mat,
        "plant_rate": pl_r,
        "defuse_given_plant": df_r / max(pl_r, 1e-8) if pl_r > 0 else 0.0,
        "atk_dry_deaths_per_round": float(np.mean(dry_atk)),
        "def_dry_deaths_per_round": float(np.mean(dry_def)),
        "atk_peeks_per_round": float(np.mean(peeks_atk)),
        "mean_steps": float(np.mean(steps_list)),
    }


def _run_league_seed_job(task: tuple[int, dict, int, int, str, str, bool]) -> dict:
    """Train Gen0 Atk, Gen1 Def, Gen2 Atk, Gen3 Def (PFSP league) & Oracle for one seed."""
    cand_idx, hp_dict, s_tr, s_eval, root_str, pool_name, run_oracle = task
    root = Path(root_str)
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    train_cfgs = load_config_pool(root / "configs" / "train_configs.json")
    target_cfgs = load_config_pool(root / "configs" / f"{pool_name}.json")
    hp = Phase2Hyperparams(**hp_dict)
    dev = torch.device("cpu")
    def_steps = int(round(hp.total_timesteps * hp.def_steps_mult))

    # 1. Gen 0 Attacker vs camper + patrol_and_peek
    gen0_atk, st0 = train_league_agent(graph, train_cfgs, "atk_gen0", hp, s_tr, dev)
    # 2A. Defender Retake Curriculum Pre-drill (clear ~90k defusal exploration barrier on train_configs)
    pre_steps = min(hp.retake_pretrain_steps, hp.total_timesteps)
    def_pre, st_pre = train_league_agent(
        graph, train_cfgs, "def_pretrain", hp, s_tr + 50, dev, timesteps_override=pre_steps
    )
    # 2B. Gen 1 Defender (warm-started from Retake Drill) vs Gen0 Atk + Rush + Good + Retake retention
    init_def1 = {k: v.clone() for k, v in def_pre.state_dict().items()}
    gen1_def, st1 = train_league_agent(
        graph,
        train_cfgs,
        "def_gen1",
        hp,
        s_tr + 100,
        dev,
        opp_models={"gen0": gen0_atk},
        init_state_dict=init_def1,
        timesteps_override=def_steps,
    )
    # 3. Gen 2 Attacker (warm-started from Gen0) vs Gen1 Def (50%) + camper (25%) + patrol (25%)
    init_atk2 = {k: v.clone() for k, v in gen0_atk.state_dict().items()} if hp.warm_start_gen2 else None
    gen2_atk, st2 = train_league_agent(
        graph, train_cfgs, "atk_gen2", hp, s_tr + 200, dev, opp_models={"def1": gen1_def}, init_state_dict=init_atk2
    )
    # 4. Gen 3 Defender (warm-started from Gen1 PFSP league response) vs Gen2 + Gen0 + Good + Rush + Retake
    init_def3 = {k: v.clone() for k, v in gen1_def.state_dict().items()} if hp.warm_start_gen2 else None
    gen3_def, st3 = train_league_agent(
        graph,
        train_cfgs,
        "def_gen3",
        hp,
        s_tr + 400,
        dev,
        opp_models={"gen2": gen2_atk, "gen0": gen0_atk},
        init_state_dict=init_def3,
        timesteps_override=hp.total_timesteps,
    )

    gen0_orc = None
    st_orc = None
    if run_oracle:
        gen0_orc, st_orc = train_league_agent(
            graph, train_cfgs, "atk_gen0", hp, s_tr + 300, dev, oracle_actor=True
        )

    if pool_name == "eval_configs":
        ckpt_dir = root / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(gen0_atk.state_dict(), ckpt_dir / f"v2_ppo_atk_gen0_seed{s_tr}.pt")
        torch.save(gen1_def.state_dict(), ckpt_dir / f"v2_ppo_def_gen1_seed{s_tr}.pt")
        torch.save(gen2_atk.state_dict(), ckpt_dir / f"v2_ppo_atk_gen2_seed{s_tr}.pt")
        torch.save(gen3_def.state_dict(), ckpt_dir / f"v2_ppo_def_gen3_seed{s_tr}.pt")
        if gen0_orc is not None:
            torch.save(gen0_orc.state_dict(), ckpt_dir / f"v2_ppo_oracle_seed{s_tr}.pt")

    n_ep = 200 if pool_name == "tune_configs" else 500
    atk_models: dict[str, str | nn.Module] = {
        "ppo_atk_gen0": gen0_atk,
        "ppo_atk_gen2": gen2_atk,
    }
    if gen0_orc is not None:
        atk_models["ppo_oracle"] = gen0_orc
    if pool_name == "eval_configs":
        atk_models["random_valid"] = "random_valid"
        atk_models["shortest_path_rush"] = "shortest_path_rush"
        atk_models["good_scripted"] = "good_scripted"
    else:
        atk_models["good_scripted"] = "good_scripted"

    def_models: dict[str, str | nn.Module] = {
        "camper": "camper",
        "patrol_and_peek": "patrol_and_peek",
        "ppo_def_gen1": gen1_def,
        "ppo_def_gen3": gen3_def,
    }
    if pool_name == "eval_configs":
        def_models["aggressive_rusher"] = "aggressive_rusher"

    matrix = {}
    for aname, amod in atk_models.items():
        matrix[aname] = {}
        for dname, dmod in def_models.items():
            # During tune_configs, skip redundant cells where both atk and def are static scripted
            if pool_name == "tune_configs" and aname == "good_scripted" and dname in ("camper", "patrol_and_peek"):
                continue
            r = eval_v2_matchup(graph, target_cfgs, amod, dmod, [s_eval], n_ep, dev, deterministic=hp.eval_deterministic)
            row_entry = {
                "eval_row": r["win_matrix"][0].tolist(),
                "plant_rate": r["plant_rate"],
                "defuse_given_plant": r["defuse_given_plant"],
                "atk_dry": r["atk_dry_deaths_per_round"],
                "def_dry": r["def_dry_deaths_per_round"],
                "atk_peeks": r["atk_peeks_per_round"],
                "mean_steps": r["mean_steps"],
            }
            if pool_name == "eval_configs" and aname in ("ppo_atk_gen0", "ppo_atk_gen2", "ppo_oracle"):
                tr = eval_v2_matchup(graph, train_cfgs, amod, dmod, [s_eval], 200, dev, deterministic=hp.eval_deterministic)
                row_entry["train_atk_wr"] = float(np.mean(tr["win_matrix"][0]))
            matrix[aname][dname] = row_entry

    return {
        "cand_idx": cand_idx,
        "s_tr": s_tr,
        "s_eval": s_eval,
        "train_stats": {"gen0": st0, "gen1_def": st1, "gen2_atk": st2, "gen3_def": st3, "oracle": st_orc},
        "matrix": matrix,
    }


def _aggregate_cell(rows: list[dict], n_interp: int) -> dict:
    mat = np.array([r["eval_row"] for r in rows], dtype=np.float64)
    atk_wr, lo, hi = two_way_bootstrap_ci(mat)
    interp_wr, ilo, ihi = two_way_bootstrap_ci(mat[:, :n_interp])
    extrap_wr, elo, ehi = two_way_bootstrap_ci(mat[:, n_interp:])
    out = {
        "atk_win_rate": atk_wr,
        "atk_ci95": [lo, hi],
        "def_win_rate": 1.0 - atk_wr,
        "def_ci95": [1.0 - hi, 1.0 - lo],
        "interp_atk_wr": interp_wr,
        "interp_ci95": [ilo, ihi],
        "extrap_atk_wr": extrap_wr,
        "extrap_ci95": [elo, ehi],
        "plant_rate": float(np.mean([r["plant_rate"] for r in rows])),
        "defuse_given_plant": float(np.mean([r["defuse_given_plant"] for r in rows])),
        "atk_dry_deaths_per_round": float(np.mean([r["atk_dry"] for r in rows])),
        "def_dry_deaths_per_round": float(np.mean([r["def_dry"] for r in rows])),
        "atk_peeks_per_round": float(np.mean([r["atk_peeks"] for r in rows])),
        "mean_steps": float(np.mean([r["mean_steps"] for r in rows])),
        "win_matrix": mat.tolist(),
    }
    if "train_atk_wr" in rows[0]:
        tr_wr = float(np.mean([r["train_atk_wr"] for r in rows]))
        out["train_atk_wr"] = tr_wr
        out["gen_gap"] = tr_wr - atk_wr
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tune", "league"], default="tune")
    parser.add_argument("--timesteps", type=int, default=450_000)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    eval_cfgs = load_config_pool(root / "configs" / "eval_configs.json")
    git_sha = get_git_commit(root)

    if args.mode == "tune":
        # Fixed tuning budget <= 10 configs strictly on tune_configs and TUNE_SEEDS
        candidates = [
            Phase2Hyperparams(lr=4e-4, ent_coef=0.015, ent_coef_end=0.001, retake_pretrain_steps=192_000, eval_deterministic=False, total_timesteps=args.timesteps),
            Phase2Hyperparams(lr=3e-4, ent_coef=0.012, ent_coef_end=0.001, retake_pretrain_steps=192_000, eval_deterministic=False, total_timesteps=args.timesteps),
        ]
        assert len(candidates) <= 10
        jobs = [
            (ci, asdict(hp), s_tr, s_tu, str(root), "tune_configs", False)
            for ci, hp in enumerate(candidates)
            for s_tr, s_tu in zip(TRAIN_SEEDS[:3], TUNE_SEEDS[:3])
        ]
        print(f"Phase-2 Tune (v0.2.1): {len(candidates)} configs x 3 seeds = {len(jobs)} jobs on {args.workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            res = list(pool.map(_run_league_seed_job, jobs))

        all_tune = []
        for ci, hp in enumerate(candidates):
            c_rows = [r for r in res if r["cand_idx"] == ci]
            gen2_cam = float(np.mean([r["matrix"]["ppo_atk_gen2"]["camper"]["eval_row"] for r in c_rows]))
            gen2_pat = float(np.mean([r["matrix"]["ppo_atk_gen2"]["patrol_and_peek"]["eval_row"] for r in c_rows]))
            gen2_def3 = float(np.mean([r["matrix"]["ppo_atk_gen2"]["ppo_def_gen3"]["eval_row"] for r in c_rows]))
            gen0_vs_def3 = float(np.mean([r["matrix"]["ppo_atk_gen0"]["ppo_def_gen3"]["eval_row"] for r in c_rows]))
            good_vs_def3 = float(np.mean([r["matrix"]["good_scripted"]["ppo_def_gen3"]["eval_row"] for r in c_rows]))
            def3_defuse = float(np.mean([r["matrix"]["good_scripted"]["ppo_def_gen3"]["defuse_given_plant"] for r in c_rows]))
            def_strength = 1.0 - (0.5 * good_vs_def3 + 0.25 * gen0_vs_def3 + 0.25 * gen2_def3)
            atk_strength = 0.5 * (gen2_cam + gen2_pat)
            score = 0.45 * atk_strength + 0.55 * def_strength
            entry = {
                "idx": ci,
                "hp": asdict(hp),
                "tune_gen2_camper_wr": gen2_cam,
                "tune_gen2_patrol_wr": gen2_pat,
                "tune_gen2_vs_def3_wr": gen2_def3,
                "tune_def3_vs_good_def_wr": 1.0 - good_vs_def3,
                "tune_def3_vs_gen0_def_wr": 1.0 - gen0_vs_def3,
                "tune_def3_good_defuse_given_plant": def3_defuse,
                "score": score,
            }
            all_tune.append(entry)
            print(
                f"Tune {ci} (lr={hp.lr}, ent={hp.ent_coef}, det={hp.eval_deterministic}): "
                f"Gen2(cam={gen2_cam*100:.1f}%, pat={gen2_pat*100:.1f}%, vsD3={gen2_def3*100:.1f}%) | "
                f"Def3WR(vsGood={entry['tune_def3_vs_good_def_wr']*100:.1f}% [def|pl={def3_defuse*100:.1f}%], "
                f"vsGen0={entry['tune_def3_vs_gen0_def_wr']*100:.1f}%) | score={score*100:.2f}%",
                flush=True,
            )
        best = max(all_tune, key=lambda x: x["score"])
        out_p = root / "outputs" / "tune_v2_results.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"env_version": ENV_V2_VERSION, "git_commit": git_sha, "best": best, "all": all_tune}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved {out_p} | best idx={best['idx']}", flush=True)
        return

    # Full 5-seed Phase-2 League training + Round-Robin Matrix on eval_configs
    tune_p = root / "outputs" / "tune_v2_results.json"
    if tune_p.exists():
        hp = Phase2Hyperparams(**json.loads(tune_p.read_text(encoding="utf-8"))["best"]["hp"])
        hp.total_timesteps = args.timesteps
    else:
        hp = Phase2Hyperparams(total_timesteps=args.timesteps)

    print(
        f"Phase-2 League | ENV_V2={ENV_V2_VERSION} | git={git_sha[:8]} | workers={args.workers} | hp={hp}",
        flush=True,
    )
    jobs = [
        (0, asdict(hp), s_tr, s_ev, str(root), "eval_configs", True)
        for s_tr, s_ev in zip(TRAIN_SEEDS, EVAL_SEEDS)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        seed_results = list(pool.map(_run_league_seed_job, jobs))

    n_interp = sum(1 for c in eval_cfgs if c.split == "eval_interp")
    atk_names = ["random_valid", "shortest_path_rush", "good_scripted", "ppo_atk_gen0", "ppo_atk_gen2", "ppo_oracle"]
    def_names = ["camper", "patrol_and_peek", "aggressive_rusher", "ppo_def_gen1", "ppo_def_gen3"]

    agg_matrix: dict[str, dict[str, dict]] = {}
    for an in atk_names:
        agg_matrix[an] = {}
        for dn in def_names:
            rows = [sr["matrix"][an][dn] for sr in seed_results]
            agg_matrix[an][dn] = _aggregate_cell(rows, n_interp)

    # Phase-2 Gate checks (95% two-way bootstrap CIs of pairwise differences)
    def diff_ci(a_cell: dict, b_cell: dict, invert_for_def: bool = False) -> tuple[float, float, float]:
        ma = np.array(a_cell["win_matrix"], dtype=np.float64)
        mb = np.array(b_cell["win_matrix"], dtype=np.float64)
        d = (mb - ma) if invert_for_def else (ma - mb)
        return two_way_bootstrap_ci(d)

    c_gen2_vs_rand = diff_ci(agg_matrix["ppo_atk_gen2"]["camper"], agg_matrix["random_valid"]["camper"])
    c_gen2_vs_rush = diff_ci(agg_matrix["ppo_atk_gen2"]["camper"], agg_matrix["shortest_path_rush"]["camper"])
    c_def3_vs_cam_good = diff_ci(agg_matrix["good_scripted"]["ppo_def_gen3"], agg_matrix["good_scripted"]["camper"], invert_for_def=True)
    c_def3_vs_pat_good = diff_ci(agg_matrix["good_scripted"]["ppo_def_gen3"], agg_matrix["good_scripted"]["patrol_and_peek"], invert_for_def=True)
    c_def3_vs_cam_g0 = diff_ci(agg_matrix["ppo_atk_gen0"]["ppo_def_gen3"], agg_matrix["ppo_atk_gen0"]["camper"], invert_for_def=True)
    c_def3_vs_pat_g0 = diff_ci(agg_matrix["ppo_atk_gen0"]["ppo_def_gen3"], agg_matrix["ppo_atk_gen0"]["patrol_and_peek"], invert_for_def=True)
    c_def3_vs_cam_g2 = diff_ci(agg_matrix["ppo_atk_gen2"]["ppo_def_gen3"], agg_matrix["ppo_atk_gen2"]["camper"], invert_for_def=True)
    c_def3_vs_def1_g2 = diff_ci(agg_matrix["ppo_atk_gen2"]["ppo_def_gen3"], agg_matrix["ppo_atk_gen2"]["ppo_def_gen1"], invert_for_def=True)
    c_gen2_vs_gen0_on_def1 = diff_ci(agg_matrix["ppo_atk_gen2"]["ppo_def_gen1"], agg_matrix["ppo_atk_gen0"]["ppo_def_gen1"])

    dry_gen2 = agg_matrix["ppo_atk_gen2"]["camper"]["atk_dry_deaths_per_round"]
    dry_rush = agg_matrix["shortest_path_rush"]["camper"]["atk_dry_deaths_per_round"]
    gate_checks = {
        "atk_gen2_beats_random_camper_ci": list(c_gen2_vs_rand),
        "atk_gen2_beats_rush_camper_ci": list(c_gen2_vs_rush),
        "atk_gen2_lower_dry_than_rush": dry_gen2 < dry_rush,
        "def_gen3_vs_camper_against_good_ci": list(c_def3_vs_cam_good),
        "def_gen3_vs_patrol_against_good_ci": list(c_def3_vs_pat_good),
        "def_gen3_vs_camper_against_gen0_ci": list(c_def3_vs_cam_g0),
        "def_gen3_vs_patrol_against_gen0_ci": list(c_def3_vs_pat_g0),
        "def_gen3_vs_camper_against_gen2_ci": list(c_def3_vs_cam_g2),
        "def_gen3_vs_def1_against_gen2_ci": list(c_def3_vs_def1_g2),
        "gen2_vs_gen0_against_def_gen1_ci": list(c_gen2_vs_gen0_on_def1),
    }
    phase2_pass = bool(
        c_gen2_vs_rand[1] > 0.0
        and c_gen2_vs_rush[1] > 0.0
        and dry_gen2 < dry_rush
        and c_def3_vs_cam_good[1] > 0.0
        and c_def3_vs_pat_good[1] > 0.0
    )

    report = {
        "env_version": ENV_V2_VERSION,
        "git_commit": git_sha,
        "hyperparams": asdict(hp),
        "matrix": agg_matrix,
        "gate_checks": gate_checks,
        "phase2_pass": phase2_pass,
        "train_curves": [sr["train_stats"] for sr in seed_results],
    }
    out_p = root / "outputs" / "phase2_league_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Phase-2 Round-Robin Attacker Win Rate Matrix (eval_configs, 5 seeds × 500 eps) ===")
    hdr = f"{'Attacker \\\\ Defender':22s} | " + " | ".join(f"{dn:16s}" for dn in def_names)
    print(hdr)
    print("-" * len(hdr))
    for an in atk_names:
        cells = []
        for dn in def_names:
            c = agg_matrix[an][dn]
            cells.append(f"{c['atk_win_rate']*100:5.1f}% [{c['atk_ci95'][0]*100:4.1f},{c['atk_ci95'][1]*100:4.1f}]")
        print(f"{an:22s} | " + " | ".join(f"{x:16s}" for x in cells))

    print(f"\nPhase-2 PASS: {phase2_pass} | checks={json.dumps(gate_checks, indent=2)}")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
