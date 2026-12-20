"""Masked CTDE PPO trainer, hyperparameter tuner (<=10 configs on tune), and Phase-1 Gate evaluator."""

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
from mirage_pomdp.bots import GoodScriptedAttackerPolicy, RandomValidPolicy, ShortestPathRushPolicy
from mirage_pomdp.configs import ScenarioConfig, load_config_pool
from mirage_pomdp.env import ENV_VERSION, MODE_HOLDING, MirageTacticalEnv
from mirage_pomdp.graph import MirageGraph
from mirage_pomdp.ppo import MaskedGRUActorCritic, MaskedMLPActorCritic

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
class PPOHyperparams:
    lr: float = 3e-4
    ent_coef: float = 0.020
    ent_coef_end: float = 0.003
    vf_coef: float = 0.5
    clip_coef: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 4
    num_minibatches: int = 4
    rollout_steps: int = 64
    num_envs: int = 32
    hidden_dim: int = 192
    max_grad_norm: float = 0.5
    total_timesteps: int = 500_000
    eval_deterministic: bool = True


class MixedTrainEnv:
    """Pairs 16 camper envs + 16 patrol_and_peek envs into one B=32 training batch."""

    def __init__(
        self,
        graph: MirageGraph,
        configs: list[ScenarioConfig],
        num_envs: int = 32,
        use_hmm: bool = True,
        seed: int = 0,
    ) -> None:
        assert num_envs % 2 == 0
        half = num_envs // 2
        self.half = half
        self.num_envs = num_envs
        self.env_camper = MirageTacticalEnv(
            graph=graph,
            configs=configs,
            num_envs=half,
            bot_archetype="camper",
            use_hmm=use_hmm,
            auto_reset=True,
            seed=seed,
        )
        self.env_patrol = MirageTacticalEnv(
            graph=graph,
            configs=configs,
            num_envs=half,
            bot_archetype="patrol_and_peek",
            use_hmm=use_hmm,
            auto_reset=True,
            seed=seed + 10_000,
        )
        self.actor_obs_dim = self.env_camper.actor_obs_dim
        self.oracle_obs_dim = self.env_camper.oracle_obs_dim
        self.num_actions = self.env_camper.num_actions
        self.max_deg = self.env_camper.max_deg

    def reset(self, seed: int | None = None):
        o1, _ = self.env_camper.reset(seed=seed)
        o2, _ = self.env_patrol.reset(seed=(seed + 10_000) if seed is not None else None)
        return self._merge_obs(o1, o2)

    def _merge_obs(self, o1: dict[str, np.ndarray], o2: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            "actor_obs": np.concatenate([o1["actor_obs"], o2["actor_obs"]], axis=0),
            "oracle_obs": np.concatenate([o1["oracle_obs"], o2["oracle_obs"]], axis=0),
            "action_mask": np.concatenate([o1["action_mask"], o2["action_mask"]], axis=0),
        }

    def alive_mask(self) -> np.ndarray:
        return np.concatenate([self.env_camper.atk_hp > 0.0, self.env_patrol.atk_hp > 0.0], axis=0)

    def step(self, actions: np.ndarray):
        o1, r1, t1, tr1, i1 = self.env_camper.step(actions[: self.half])
        o2, r2, t2, tr2, i2 = self.env_patrol.step(actions[self.half :])
        obs = self._merge_obs(o1, o2)
        rew = np.concatenate([r1, r2], axis=0)
        done = np.concatenate([t1 | tr1, t2 | tr2], axis=0)
        wins = np.concatenate([i1["attacker_win"], i2["attacker_win"]], axis=0)
        return obs, rew, done, wins


def build_model(
    variant: str,
    actor_dim: int,
    oracle_dim: int,
    num_actions: int,
    max_deg: int,
    hidden_dim: int,
    norm_centroids: np.ndarray | None = None,
    facing_vecs: np.ndarray | None = None,
    vis_fov: np.ndarray | None = None,
    neighbors: np.ndarray | None = None,
    dist_mat: np.ndarray | None = None,
) -> nn.Module:
    own_slice_dim = 14 + 4 * max_deg
    tactical_dim = 14 + 4 * max_deg + 9 + 18
    if variant in ("ppo_mlp_hmm", "ppo_mlp_nohmm"):
        return MaskedMLPActorCritic(
            actor_dim,
            oracle_dim,
            num_actions,
            hidden_dim=hidden_dim,
            tactical_dim=tactical_dim,
        )
    if variant == "ppo_oracle":
        return MaskedMLPActorCritic(
            actor_dim,
            oracle_dim,
            num_actions,
            hidden_dim=hidden_dim,
            oracle_actor=True,
            own_slice_dim=own_slice_dim,
            tactical_dim=tactical_dim,
            norm_centroids=norm_centroids,
            facing_vecs=facing_vecs,
            vis_fov=vis_fov,
            neighbors=neighbors,
            dist_mat=dist_mat,
        )
    if variant == "ppo_gru_hmm":
        return MaskedGRUActorCritic(
            actor_dim,
            oracle_dim,
            num_actions,
            hidden_dim=hidden_dim,
            tactical_dim=tactical_dim,
        )
    raise ValueError(f"Unknown variant: {variant}")


def train_one_seed(
    graph: MirageGraph,
    train_configs: list[ScenarioConfig],
    variant: str,
    hp: PPOHyperparams,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_hmm = variant != "ppo_mlp_nohmm"
    is_gru = variant == "ppo_gru_hmm"

    B = hp.num_envs
    env = MixedTrainEnv(graph, train_configs, num_envs=B, use_hmm=use_hmm, seed=seed)
    model = build_model(
        variant,
        env.actor_obs_dim,
        env.oracle_obs_dim,
        env.num_actions,
        env.max_deg,
        hp.hidden_dim,
        norm_centroids=env.env_camper.norm_centroids,
        facing_vecs=env.env_camper.facing_vecs,
        vis_fov=graph.vis_fov,
        neighbors=graph.neighbors,
        dist_mat=graph.dist,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr, eps=1e-5)

    T = hp.rollout_steps
    num_updates = max(1, hp.total_timesteps // (T * B))
    obs = env.reset(seed=seed)
    next_done = np.zeros(B, dtype=np.float32)
    hidden = model.initial_hidden(B, device) if is_gru else None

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

        init_hidden = hidden.detach().clone() if is_gru and hidden is not None else None

        for step in range(T):
            b_dones[step] = torch.as_tensor(next_done, device=device)
            if is_gru and hidden is not None:
                reset_m = torch.as_tensor(1.0 - next_done, device=device).view(B, 1, 1)
                hidden = hidden * reset_m

            ao = torch.as_tensor(obs["actor_obs"], device=device)
            oo = torch.as_tensor(obs["oracle_obs"], device=device)
            am = torch.as_tensor(obs["action_mask"], device=device)
            b_actor[step] = ao
            b_oracle[step] = oo
            b_masks[step] = am
            b_alive[step] = torch.as_tensor(env.alive_mask().astype(np.float32), device=device)

            with torch.no_grad():
                act, logp, _, val, hidden = model.get_action_and_value(ao, oo, am, hidden=hidden)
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
                delta = b_rewards[t] + hp.gamma * next_values * next_nonterminal - b_values[t]
                last_gae = delta + hp.gamma * hp.gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + b_values

        if is_gru:
            assert init_hidden is not None
            mb_size = max(1, B // hp.num_minibatches)
            env_perm = np.arange(B)
            for _ in range(hp.update_epochs):
                np.random.shuffle(env_perm)
                for start in range(0, B, mb_size):
                    idx = env_perm[start : start + mb_size]
                    new_lp, ent, new_val = model.evaluate_sequences(
                        b_actor[:, idx],
                        b_oracle[:, idx],
                        b_masks[:, idx],
                        b_actions[:, idx],
                        b_dones[:, idx],
                        init_hidden[idx],
                    )
                    logratio = new_lp - b_logprobs[:, idx]
                    ratio = logratio.exp()
                    mb_adv = advantages[:, idx]
                    mb_adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    adv_exp = mb_adv_norm.unsqueeze(-1).expand_as(ratio)
                    alive_m = b_alive[:, idx]
                    denom = alive_m.sum().clamp(min=1.0)

                    pg1 = -adv_exp * ratio
                    pg2 = -adv_exp * torch.clamp(ratio, 1.0 - hp.clip_coef, 1.0 + hp.clip_coef)
                    pg_loss = (torch.max(pg1, pg2) * alive_m).sum() / denom
                    ent_loss = (ent * alive_m).sum() / denom
                    v_loss = 0.5 * ((new_val - returns[:, idx]) ** 2).mean()
                    loss = pg_loss - cur_ent_coef * ent_loss + hp.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), hp.max_grad_norm)
                    optimizer.step()
        else:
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
                    logratio = new_lp - flat_logprobs[mb]
                    ratio = logratio.exp()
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
    train_tail_wr = float(np.mean(ep_wins_recent[-200:])) if ep_wins_recent else 0.0
    return model, {
        "train_sps": (num_updates * T * B) / max(elapsed, 1e-6),
        "tail_wr": train_tail_wr,
        "curve": curve,
    }


@torch.no_grad()
def eval_ppo_model(
    model: nn.Module,
    graph: MirageGraph,
    configs: list[ScenarioConfig],
    bot_archetype: str,
    seeds: list[int],
    episodes_per_seed: int,
    use_hmm: bool,
    is_gru: bool,
    device: torch.device,
    deterministic: bool = False,
) -> dict:
    model.eval()
    n_cfgs = len(configs)
    n_seeds = len(seeds)
    seed_cfg_wins = np.zeros((n_seeds, n_cfgs), dtype=np.float64)
    seed_cfg_counts = np.zeros((n_seeds, n_cfgs), dtype=np.int32)
    dry_deaths: list[float] = []
    peeks: list[float] = []
    steps_list: list[float] = []

    batch = min(32, episodes_per_seed)
    for s_i, seed in enumerate(seeds):
        env = MirageTacticalEnv(
            graph=graph,
            configs=configs,
            num_envs=batch,
            bot_archetype=bot_archetype,
            use_hmm=use_hmm,
            auto_reset=False,
            seed=seed,
        )
        done_eps = 0
        while done_eps < episodes_per_seed:
            n_cur = min(batch, episodes_per_seed - done_eps)
            cfg_idx = np.array([(done_eps + j) % n_cfgs for j in range(batch)], dtype=np.int32)
            obs, _ = env.reset(config_indices=cfg_idx)
            hidden = model.initial_hidden(batch, device) if is_gru else None
            finished = np.zeros(batch, dtype=bool)

            for _ in range(env.max_steps + 1):
                ao = torch.as_tensor(obs["actor_obs"], device=device)
                oo = torch.as_tensor(obs["oracle_obs"], device=device)
                am = torch.as_tensor(obs["action_mask"], device=device)
                act, _, _, _, hidden = model.get_action_and_value(
                    ao, oo, am, hidden=hidden, deterministic=deterministic
                )
                obs, _, term, trunc, info = env.step(act.cpu().numpy())
                newly = (term | trunc) & (~finished)
                if np.any(newly):
                    for b in np.where(newly)[0]:
                        if b < n_cur:
                            c_idx = int(info["env_cfg_idx"][b])
                            seed_cfg_wins[s_i, c_idx] += float(info["attacker_win"][b])
                            seed_cfg_counts[s_i, c_idx] += 1
                            dry_deaths.append(float(info["dry_peek_deaths"][b]))
                            peeks.append(float(info["ep_peeks"][b]))
                            steps_list.append(float(info["steps"][b]))
                    finished |= term | trunc
                if np.all(finished[:n_cur]):
                    break
            done_eps += n_cur

    win_mat = seed_cfg_wins / np.maximum(seed_cfg_counts, 1)
    mean_wr, lo, hi = two_way_bootstrap_ci(win_mat)
    return {
        "win_rate": mean_wr,
        "ci95": [lo, hi],
        "win_matrix": win_mat,
        "dry_peek_deaths_per_round": float(np.mean(dry_deaths)),
        "peeks_per_round": float(np.mean(peeks)),
        "mean_steps": float(np.mean(steps_list)),
    }


def _tune_job(task: tuple[int, dict, int, int, str]) -> dict:
    idx, hp_dict, s_tr, s_tu, root_str = task
    root = Path(root_str)
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    train_cfgs = load_config_pool(root / "configs" / "train_configs.json")
    tune_cfgs = load_config_pool(root / "configs" / "tune_configs.json")
    hp = PPOHyperparams(**hp_dict)
    dev = torch.device("cpu")
    m, stats = train_one_seed(graph, train_cfgs, "ppo_mlp_hmm", hp, s_tr, dev)
    rc = eval_ppo_model(
        m, graph, tune_cfgs, "camper", [s_tu], 200, True, False, dev,
        deterministic=hp.eval_deterministic,
    )
    rp = eval_ppo_model(
        m, graph, tune_cfgs, "patrol_and_peek", [s_tu], 200, True, False, dev,
        deterministic=hp.eval_deterministic,
    )
    return {
        "idx": idx,
        "s_tr": s_tr,
        "c_mat": rc["win_matrix"][0].tolist(),
        "p_mat": rp["win_matrix"][0].tolist(),
        "dry": rc["dry_peek_deaths_per_round"],
        "sps": stats["train_sps"],
    }


def _gate_seed_job(task: tuple[str, dict, int, int, str]) -> dict:
    var, hp_dict, s_tr, s_ev, root_str = task
    root = Path(root_str)
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    train_cfgs = load_config_pool(root / "configs" / "train_configs.json")
    eval_cfgs = load_config_pool(root / "configs" / "eval_configs.json")
    hp = PPOHyperparams(**hp_dict)
    dev = torch.device("cpu")
    use_hmm = var != "ppo_mlp_nohmm"
    is_gru = var == "ppo_gru_hmm"

    m, stats = train_one_seed(graph, train_cfgs, var, hp, s_tr, dev)
    ckpt_dir = root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), ckpt_dir / f"{var}_seed{s_tr}.pt")

    per_bot = {}
    for bot in ("camper", "patrol_and_peek", "aggressive_rusher"):
        er = eval_ppo_model(
            m, graph, eval_cfgs, bot, [s_ev], 500, use_hmm, is_gru, dev,
            deterministic=hp.eval_deterministic,
        )
        tr_r = eval_ppo_model(
            m, graph, train_cfgs, bot, [s_ev], 200, use_hmm, is_gru, dev,
            deterministic=hp.eval_deterministic,
        )
        per_bot[bot] = {
            "eval_row": er["win_matrix"][0].tolist(),
            "train_wr": float(np.mean(tr_r["win_matrix"][0])),
            "dry": er["dry_peek_deaths_per_round"],
            "peeks": er["peeks_per_round"],
            "steps": er["mean_steps"],
        }
    return {
        "var": var,
        "s_tr": s_tr,
        "s_ev": s_ev,
        "tail_wr": stats["tail_wr"],
        "train_sps": stats["train_sps"],
        "curve": stats["curve"],
        "per_bot": per_bot,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tune", "gate"], default="tune")
    parser.add_argument("--timesteps", type=int, default=350_000)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    eval_cfgs = load_config_pool(root / "configs" / "eval_configs.json")
    git_sha = get_git_commit(root)

    if args.mode == "tune":
        # Fixed tuning budget <= 10 configs strictly on tune_configs and tune_seeds
        candidates = [
            PPOHyperparams(lr=3e-4, ent_coef=0.015, hidden_dim=192, total_timesteps=args.timesteps, eval_deterministic=False),
            PPOHyperparams(lr=5e-4, ent_coef=0.015, hidden_dim=192, total_timesteps=args.timesteps, eval_deterministic=False),
            PPOHyperparams(lr=3e-4, ent_coef=0.025, hidden_dim=192, total_timesteps=args.timesteps, eval_deterministic=False),
            PPOHyperparams(lr=4e-4, ent_coef=0.015, hidden_dim=256, total_timesteps=args.timesteps, eval_deterministic=False),
            PPOHyperparams(lr=3e-4, ent_coef=0.015, hidden_dim=192, total_timesteps=args.timesteps, eval_deterministic=True),
        ]
        assert len(candidates) <= 10
        jobs = [
            (idx, asdict(hp), s_tr, s_tu, str(root))
            for idx, hp in enumerate(candidates)
            for s_tr, s_tu in zip(TRAIN_SEEDS[:3], TUNE_SEEDS[:3])
        ]
        print(f"Tuning {len(candidates)} configs x 3 seeds = {len(jobs)} runs on {args.workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_tune_job, jobs))

        tune_out = []
        for idx, hp in enumerate(candidates):
            rows = [r for r in results if r["idx"] == idx]
            c_wr = float(np.mean([r["c_mat"] for r in rows]))
            p_wr = float(np.mean([r["p_mat"] for r in rows]))
            score = 0.5 * (c_wr + p_wr)
            entry = {
                "idx": idx,
                "hp": asdict(hp),
                "tune_camper_wr": c_wr,
                "tune_patrol_wr": p_wr,
                "tune_mean_wr": score,
                "tune_camper_dry_deaths": float(np.mean([r["dry"] for r in rows])),
            }
            tune_out.append(entry)
            print(
                f"Tune {idx}: lr={hp.lr} ent={hp.ent_coef} H={hp.hidden_dim} ep={hp.update_epochs} -> "
                f"camper={c_wr*100:.2f}% patrol={p_wr*100:.2f}% mean={score*100:.2f}% dry={entry['tune_camper_dry_deaths']:.3f}",
                flush=True,
            )
        best = max(tune_out, key=lambda x: x["tune_mean_wr"])
        out_p = root / "outputs" / "tune_results.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {"env_version": ENV_VERSION, "git_commit": git_sha, "best": best, "all": tune_out},
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Best tune config #{best['idx']} saved to {out_p}", flush=True)
        return

    # Final Phase-1 Gate training & evaluation across all 5 seeds
    tune_file = root / "outputs" / "tune_results.json"
    if tune_file.exists():
        best_hp_dict = json.loads(tune_file.read_text(encoding="utf-8"))["best"]["hp"]
        hp = PPOHyperparams(**best_hp_dict)
        hp.total_timesteps = args.timesteps
    else:
        hp = PPOHyperparams(total_timesteps=args.timesteps)

    print(
        f"Running Phase-1 Gate | ENV_VERSION={ENV_VERSION} | git={git_sha[:8]} | workers={args.workers} | hp={hp}",
        flush=True,
    )
    from calibrate_baselines import eval_policy_on_pool

    baseline_cache = {}
    for bot in ("camper", "patrol_and_peek", "aggressive_rusher"):
        baseline_cache[bot] = {}
        for bname, bfac in [
            ("random_valid", lambda s: RandomValidPolicy(seed=s)),
            ("shortest_path_rush", lambda s: ShortestPathRushPolicy(seed=s)),
            ("good_scripted", lambda s: GoodScriptedAttackerPolicy()),
        ]:
            baseline_cache[bot][bname] = eval_policy_on_pool(
                graph, eval_cfgs, bfac, bot, EVAL_SEEDS, episodes_per_seed=500
            )

    variants = ["ppo_mlp_hmm", "ppo_mlp_nohmm", "ppo_gru_hmm", "ppo_oracle"]
    n_interp = sum(1 for c in eval_cfgs if c.split == "eval_interp")
    gate_report = {
        "env_version": ENV_VERSION,
        "git_commit": git_sha,
        "hyperparams": asdict(hp),
        "baselines": {
            bot: {
                bn: {k: v for k, v in bv.items() if k != "win_matrix"}
                for bn, bv in bd.items()
            }
            for bot, bd in baseline_cache.items()
        },
        "models": {},
        "learning_curves": {},
    }

    print(
        f"\n=== Launching all {len(variants) * len(TRAIN_SEEDS)} Phase-1 Gate runs across {args.workers} workers ===",
        flush=True,
    )
    all_jobs = [
        (var, asdict(hp), s_tr, s_ev, str(root))
        for var in variants
        for s_tr, s_ev in zip(TRAIN_SEEDS, EVAL_SEEDS)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        all_outs = list(pool.map(_gate_seed_job, all_jobs))

    for var in variants:
        print(f"\n=== Results for {var} (5 seeds) ===", flush=True)
        seed_outs = [sr for sr in all_outs if sr["var"] == var]

        for sr in seed_outs:
            print(
                f"  seed={sr['s_tr']} tail_wr={sr['tail_wr']*100:.1f}% sps={sr['train_sps']:,.0f}",
                flush=True,
            )
        gate_report["learning_curves"][var] = [
            {"seed": sr["s_tr"], "curve": sr["curve"]} for sr in seed_outs
        ]

        var_res = {}
        for bot in ("camper", "patrol_and_peek", "aggressive_rusher"):
            win_mat = np.asarray([sr["per_bot"][bot]["eval_row"] for sr in seed_outs], dtype=np.float64)
            wr, lo, hi = two_way_bootstrap_ci(win_mat)
            wr_i, lo_i, hi_i = two_way_bootstrap_ci(win_mat[:, :n_interp])
            wr_e, lo_e, hi_e = two_way_bootstrap_ci(win_mat[:, n_interp:])
            train_wr = float(np.mean([sr["per_bot"][bot]["train_wr"] for sr in seed_outs]))
            gen_gap = train_wr - wr
            dry_l = [sr["per_bot"][bot]["dry"] for sr in seed_outs]
            pk_l = [sr["per_bot"][bot]["peeks"] for sr in seed_outs]
            st_l = [sr["per_bot"][bot]["steps"] for sr in seed_outs]

            diff_rand = two_way_bootstrap_ci(win_mat - baseline_cache[bot]["random_valid"]["win_matrix"])
            diff_rush = two_way_bootstrap_ci(win_mat - baseline_cache[bot]["shortest_path_rush"]["win_matrix"])

            var_res[bot] = {
                "eval_win_rate": wr,
                "eval_ci95": [lo, hi],
                "interp_win_rate": wr_i,
                "interp_ci95": [lo_i, hi_i],
                "extrap_win_rate": wr_e,
                "extrap_ci95": [lo_e, hi_e],
                "train_win_rate": train_wr,
                "generalization_gap": gen_gap,
                "dry_peek_deaths_per_round": float(np.mean(dry_l)),
                "peeks_per_round": float(np.mean(pk_l)),
                "mean_steps": float(np.mean(st_l)),
                "diff_vs_random": list(diff_rand),
                "diff_vs_rush": list(diff_rush),
            }
            print(
                f"  [{var} vs {bot:17s}] eval={wr*100:5.2f}% [{lo*100:5.2f},{hi*100:5.2f}] "
                f"(I={wr_i*100:5.2f}%, E={wr_e*100:5.2f}%) gap={gen_gap*100:+5.2f}% "
                f"dry={np.mean(dry_l):.3f} diff_rush={diff_rush[0]*100:+5.2f}% [{diff_rush[1]*100:+5.2f},{diff_rush[2]*100:+5.2f}]",
                flush=True,
            )
        gate_report["models"][var] = var_res

    out_json = root / "outputs" / "phase1_gate_report.json"
    out_json.write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
