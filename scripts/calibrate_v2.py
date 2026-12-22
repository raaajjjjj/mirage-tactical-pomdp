"""Pre-training calibration & ±20% sensitivity audit for MirageTacticalEnvV2 (env-v0.2.0)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate_baselines import EVAL_SEEDS, two_way_bootstrap_ci
from mirage_pomdp.bots import (
    GoodScriptedAttackerPolicy,
    OracleScriptedAttackerPolicy,
    RandomValidPolicy,
    ShortestPathRushPolicy,
)
from mirage_pomdp.configs import load_config_pool
from mirage_pomdp.env_v2 import ENV_V2_VERSION, MirageTacticalEnvV2
from mirage_pomdp.graph import MirageGraph


def eval_v2_policy(
    graph: MirageGraph,
    configs,
    policy_factory,
    bot_archetype: str,
    seeds: list[int],
    episodes_per_seed: int = 200,
    fuse_ticks: int = 16,
    defuse_ticks: int = 5,
) -> dict:
    n_cfgs, n_seeds = len(configs), len(seeds)
    win_mat = np.zeros((n_seeds, n_cfgs), dtype=np.float64)
    cnt_mat = np.zeros((n_seeds, n_cfgs), dtype=np.int32)
    plants, defuses, detonations, drys = [], [], [], []
    batch = min(32, episodes_per_seed)

    for s_i, seed in enumerate(seeds):
        env = MirageTacticalEnvV2(
            graph=graph,
            configs=configs,
            num_envs=batch,
            bot_archetype=bot_archetype,
            fuse_ticks=fuse_ticks,
            defuse_ticks=defuse_ticks,
            auto_reset=False,
            seed=seed,
        )
        pol = policy_factory(seed)
        done_eps = 0
        while done_eps < episodes_per_seed:
            n_cur = min(batch, episodes_per_seed - done_eps)
            cfg_idx = np.array([(done_eps + j) % n_cfgs for j in range(batch)], dtype=np.int32)
            obs, _ = env.reset(config_indices=cfg_idx)
            if hasattr(pol, "reset_episode"):
                pol.reset_episode(env)
            finished = np.zeros(batch, dtype=bool)
            for _ in range(env.max_steps + env.fuse_ticks + 5):
                act = pol.act(env, obs)
                obs, _, term, trunc, info = env.step(act)
                newly = (term | trunc) & (~finished)
                if np.any(newly):
                    for b in np.where(newly)[0]:
                        if b < n_cur:
                            c = int(info["env_cfg_idx"][b])
                            win_mat[s_i, c] += float(info["attacker_win"][b])
                            cnt_mat[s_i, c] += 1
                            plants.append(float(info["bomb_planted"][b]))
                            defuses.append(float(info["defused"][b]))
                            detonations.append(float(info["fuse_detonated"][b]))
                            drys.append(float(info["dry_peek_deaths"][b]))
                    finished |= term | trunc
                if np.all(finished[:n_cur]):
                    break
            done_eps += n_cur

    wr_mat = win_mat / np.maximum(cnt_mat, 1)
    wr, lo, hi = two_way_bootstrap_ci(wr_mat)
    plant_rate = float(np.mean(plants))
    defuse_rate = float(np.mean(defuses))
    defuse_given_plant = defuse_rate / max(plant_rate, 1e-8) if plant_rate > 0 else 0.0
    return {
        "win_rate": wr,
        "ci95": [lo, hi],
        "plant_rate": plant_rate,
        "defuse_rate": defuse_rate,
        "defuse_given_plant": defuse_given_plant,
        "detonation_rate": float(np.mean(detonations)),
        "dry_peek_deaths_per_round": float(np.mean(drys)),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    calib_cfgs = load_config_pool(root / "configs" / "calib_configs.json")

    # 1. Raw auto_reset throughput benchmark (B=32)
    env_sps = MirageTacticalEnvV2(graph, calib_cfgs, num_envs=32, bot_archetype="camper", auto_reset=True, seed=0)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    n_steps = 400
    for _ in range(n_steps):
        masks = env_sps.get_action_masks()
        # Fast valid-action sample
        acts = np.zeros((32, 2), dtype=np.int32)
        for a in range(2):
            deg = graph.deg[env_sps.atk_cell[:, a]]
            acts[:, a] = rng.integers(0, 3, size=32) * env_sps.max_deg + (rng.integers(0, 12, size=32) % np.maximum(deg, 1))
        env_sps.step(acts)
    sps = (n_steps * 32) / max(time.perf_counter() - t0, 1e-6)
    print(f"env-v0.2.0 Raw Vectorized SPS (B=32, scripted retake): {sps:,.0f}", flush=True)

    # 2. Calibration baselines on calib_configs
    pols = [
        ("random_valid", lambda s: RandomValidPolicy(seed=s)),
        ("shortest_path_rush", lambda s: ShortestPathRushPolicy(seed=s)),
        ("good_scripted", lambda s: GoodScriptedAttackerPolicy()),
        ("oracle_scripted", lambda s: OracleScriptedAttackerPolicy()),
    ]
    out = {"env_version": ENV_V2_VERSION, "raw_sps_b32": float(sps), "bots": {}, "sensitivity": []}

    for bot in ("camper", "patrol_and_peek"):
        print(f"\n=== Calib Pool ({bot}, 200 eps × 5 seeds, fuse=16, defuse=5) ===", flush=True)
        out["bots"][bot] = {}
        for pname, pfac in pols:
            r = eval_v2_policy(graph, calib_cfgs, pfac, bot, EVAL_SEEDS, episodes_per_seed=200)
            out["bots"][bot][pname] = r
            print(
                f"  {pname:20s}: WR={r['win_rate']*100:5.2f}% [{r['ci95'][0]*100:5.2f},{r['ci95'][1]*100:5.2f}] | "
                f"plant={r['plant_rate']*100:5.1f}% | defuse|plant={r['defuse_given_plant']*100:5.1f}% | "
                f"dry={r['dry_peek_deaths_per_round']:.3f}",
                flush=True,
            )

    # 3. +/- 20% Sensitivity sweep on fuse_ticks (13, 16, 19) and defuse_ticks (4, 5, 6)
    print("\n=== Sensitivity Sweep on fuse_ticks & defuse_ticks (calib_configs) ===", flush=True)
    all_ok = True
    for bot in ("camper", "patrol_and_peek"):
        for fuse in (13, 16, 19):
            for dfu in (4, 5, 6):
                r_rand = eval_v2_policy(graph, calib_cfgs, lambda s: RandomValidPolicy(seed=s), bot, EVAL_SEEDS, 100, fuse, dfu)
                r_rush = eval_v2_policy(graph, calib_cfgs, lambda s: ShortestPathRushPolicy(seed=s), bot, EVAL_SEEDS, 100, fuse, dfu)
                r_good = eval_v2_policy(graph, calib_cfgs, lambda s: GoodScriptedAttackerPolicy(), bot, EVAL_SEEDS, 100, fuse, dfu)
                ordered = r_rand["win_rate"] < r_rush["win_rate"] < r_good["win_rate"]
                all_ok = all_ok and ordered
                row = {
                    "bot": bot,
                    "fuse_ticks": fuse,
                    "defuse_ticks": dfu,
                    "random_wr": r_rand["win_rate"],
                    "rush_wr": r_rush["win_rate"],
                    "good_wr": r_good["win_rate"],
                    "rush_defuse_given_plant": r_rush["defuse_given_plant"],
                    "good_defuse_given_plant": r_good["defuse_given_plant"],
                    "ordered": ordered,
                }
                out["sensitivity"].append(row)
                print(
                    f"  {bot:15s} f={fuse} d={dfu}: Rand={r_rand['win_rate']*100:4.1f}% < "
                    f"Rush={r_rush['win_rate']*100:4.1f}% (def|pl={r_rush['defuse_given_plant']*100:4.1f}%) < "
                    f"Good={r_good['win_rate']*100:4.1f}% (def|pl={r_good['defuse_given_plant']*100:4.1f}%) | ok={ordered}",
                    flush=True,
                )
    out["all_sensitivity_ordered"] = all_ok

    p = root / "outputs" / "calibration_v2.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {p} | all_sensitivity_ordered={all_ok}")


if __name__ == "__main__":
    main()
