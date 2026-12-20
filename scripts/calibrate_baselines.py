"""Lock train/tune/eval config pools, benchmark raw SPS, and calibrate baselines."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mirage_pomdp.bots import (
    GoodScriptedAttackerPolicy,
    RandomValidPolicy,
    ShortestPathRushPolicy,
)
from mirage_pomdp.configs import ScenarioConfig, generate_config_pools, save_config_pools
from mirage_pomdp.env import DuelParams, MirageTacticalEnv
from mirage_pomdp.graph import MirageGraph

EVAL_SEEDS = [101, 202, 303, 404, 505]


def two_way_bootstrap_ci(
    win_matrix: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Hierarchical/two-axis bootstrap resampling BOTH seeds (axis 0) and configs (axis 1)."""
    rng = np.random.default_rng(seed)
    n_seeds, n_cfgs = win_matrix.shape
    point = float(win_matrix.mean())
    boots = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        c_idx = rng.integers(0, n_cfgs, size=n_cfgs)
        boots[r] = float(win_matrix[np.ix_(s_idx, c_idx)].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def eval_policy_on_pool(
    graph: MirageGraph,
    configs: list[ScenarioConfig],
    policy_factory,
    bot_archetype: str,
    seeds: list[int],
    episodes_per_seed: int = 500,
    duel_params: DuelParams | None = None,
) -> dict:
    """Run exact episode batches cycling uniformly over configs for each seed."""
    n_cfgs = len(configs)
    n_seeds = len(seeds)
    # Per-(seed, config) mean win rate for two-axis bootstrap
    seed_cfg_wins = np.zeros((n_seeds, n_cfgs), dtype=np.float64)
    seed_cfg_counts = np.zeros((n_seeds, n_cfgs), dtype=np.int32)
    dry_deaths_all: list[float] = []
    steps_all: list[float] = []
    peeks_all: list[float] = []
    kills_all: list[float] = []

    batch_size = min(32, episodes_per_seed)
    for s_i, seed in enumerate(seeds):
        env = MirageTacticalEnv(
            graph=graph,
            configs=configs,
            num_envs=batch_size,
            bot_archetype=bot_archetype,
            duel_params=duel_params,
            auto_reset=False,
            seed=seed,
        )
        policy = policy_factory(seed)
        done_eps = 0
        while done_eps < episodes_per_seed:
            n_cur = min(batch_size, episodes_per_seed - done_eps)
            cfg_indices = np.array(
                [(done_eps + j) % n_cfgs for j in range(batch_size)], dtype=np.int32
            )
            obs, _ = env.reset(config_indices=cfg_indices)
            policy.reset_episode(env)
            finished = np.zeros(batch_size, dtype=bool)

            for _ in range(env.max_steps + 1):
                actions = policy.act(env, obs)
                obs, _, term, trunc, info = env.step(actions)
                newly_done = (term | trunc) & (~finished)
                if np.any(newly_done):
                    for b in np.where(newly_done)[0]:
                        if b < n_cur:
                            c_idx = int(info["env_cfg_idx"][b])
                            seed_cfg_wins[s_i, c_idx] += float(info["attacker_win"][b])
                            seed_cfg_counts[s_i, c_idx] += 1
                            dry_deaths_all.append(float(info["dry_peek_deaths"][b]))
                            steps_all.append(float(info["steps"][b]))
                            peeks_all.append(float(info["ep_peeks"][b]))
                            kills_all.append(float(info["ep_atk_kills"][b]))
                    finished |= term | trunc
                if np.all(finished[:n_cur]):
                    break
            done_eps += n_cur

    win_mat = seed_cfg_wins / np.maximum(seed_cfg_counts, 1)
    mean_wr, ci_lo, ci_hi = two_way_bootstrap_ci(win_mat)
    return {
        "win_rate": mean_wr,
        "ci95": [ci_lo, ci_hi],
        "win_matrix": win_mat,
        "dry_peek_deaths_per_round": float(np.mean(dry_deaths_all)),
        "mean_steps": float(np.mean(steps_all)),
        "peeks_per_round": float(np.mean(peeks_all)),
        "atk_kills_per_round": float(np.mean(kills_all)),
    }


def benchmark_sps(graph: MirageGraph, configs: list[ScenarioConfig], num_envs: int = 32, ticks: int = 1000) -> float:
    env = MirageTacticalEnv(
        graph=graph,
        configs=configs,
        num_envs=num_envs,
        bot_archetype="camper",
        auto_reset=True,
        seed=0,
    )
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    # Pre-sample valid actions cleanly per step without Python loop overhead inside timing
    t0 = time.perf_counter()
    for _ in range(ticks):
        masks = obs["action_mask"]
        # Vectorized argmax on uniform random noise masked by valid actions
        noise = rng.random(masks.shape, dtype=np.float32)
        noise[~masks] = -1.0
        actions = np.argmax(noise, axis=-1).astype(np.int32)
        obs, _, _, _, _ = env.step(actions)
    dt = time.perf_counter() - t0
    return float((num_envs * ticks) / dt)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    pools = generate_config_pools(graph)
    save_config_pools(pools, root / "configs")
    print(
        f"Saved fixed config pools: train={len(pools['train'])}, tune={len(pools['tune'])}, "
        f"eval={len(pools['eval'])} (interp={len(pools['eval_interp'])}, extrap={len(pools['eval_extrap'])})"
    )

    sps = benchmark_sps(graph, pools["train"], num_envs=32, ticks=1000)
    print(f"Raw vectorized env benchmark (B=32, auto_reset=True): {sps:,.0f} SPS (target >= 5,000)")

    duel = DuelParams()
    policies = {
        "random_valid": lambda s: RandomValidPolicy(seed=s),
        "shortest_path_rush": lambda s: ShortestPathRushPolicy(seed=s, commit_same_site=True),
        "good_scripted": lambda s: GoodScriptedAttackerPolicy(),
    }

    report = {"sps_b32": sps, "duel_params": duel.__dict__, "results": {}}
    for bot in ("camper", "patrol_and_peek", "aggressive_rusher"):
        print(f"\n=== Defender Bot: {bot} (500 eps x 5 eval_seeds on held-out eval pool) ===")
        bot_res = {}
        for pname, pfac in policies.items():
            res = eval_policy_on_pool(
                graph, pools["eval"], pfac, bot, EVAL_SEEDS, episodes_per_seed=500, duel_params=duel
            )
            # Also split interp vs extrap win matrices cleanly
            n_interp = len(pools["eval_interp"])
            wr_interp, lo_i, hi_i = two_way_bootstrap_ci(res["win_matrix"][:, :n_interp])
            wr_extrap, lo_e, hi_e = two_way_bootstrap_ci(res["win_matrix"][:, n_interp:])
            res_clean = {k: v for k, v in res.items() if k != "win_matrix"}
            res_clean["interp_win_rate"] = wr_interp
            res_clean["interp_ci95"] = [lo_i, hi_i]
            res_clean["extrap_win_rate"] = wr_extrap
            res_clean["extrap_ci95"] = [lo_e, hi_e]
            bot_res[pname] = res_clean
            print(
                f"  {pname:20s} | WR={res['win_rate']*100:5.2f}% [{res['ci95'][0]*100:5.2f}, {res['ci95'][1]*100:5.2f}]"
                f" (interp={wr_interp*100:5.2f}%, extrap={wr_extrap*100:5.2f}%)"
                f" | dry_deaths/rd={res['dry_peek_deaths_per_round']:.3f}"
                f" | peeks/rd={res['peeks_per_round']:.2f}"
                f" | steps={res['mean_steps']:.1f}"
            )
        report["results"][bot] = bot_res

    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'baseline_calibration.json'}")


if __name__ == "__main__":
    main()
