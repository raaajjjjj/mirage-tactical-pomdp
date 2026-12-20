"""Full calibration protocol strictly on the disjoint calib_configs.json pool.

Runs:
  1. Target ordering & ranges across Random, Rush, Good (partial-obs), and Oracle (full-obs)
     against both camper and patrol_and_peek defenders.
  2. +/- 20% sensitivity sweep over key DuelParams multipliers confirming Random < Rush < Good.
  3. Exploit scan checking for stalling/timeout-camping and zero-sightline plant wins.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate_baselines import eval_policy_on_pool, two_way_bootstrap_ci
from mirage_pomdp.bots import (
    GoodScriptedAttackerPolicy,
    OracleScriptedAttackerPolicy,
    RandomValidPolicy,
    ShortestPathRushPolicy,
)
from mirage_pomdp.configs import generate_config_pools, save_config_pools
from mirage_pomdp.env import ENV_VERSION, DuelParams, MirageTacticalEnv
from mirage_pomdp.graph import MirageGraph

CALIB_SEEDS = [201, 202, 203, 204, 205]


def run_exploit_scan(
    graph: MirageGraph,
    configs,
    policy_factory,
    bot_archetype: str,
    seeds: list[int],
    episodes_per_seed: int = 100,
) -> dict:
    """Scan trajectories for zero-sightline plant wins and timeout/stalling anomalies."""
    zero_fov_wins = 0
    zero_static_wins = 0
    total_wins = 0
    total_timeouts = 0
    total_eps = 0

    n_cfgs = len(configs)
    batch = min(32, episodes_per_seed)
    for seed in seeds:
        env = MirageTacticalEnv(
            graph=graph,
            configs=configs,
            num_envs=batch,
            bot_archetype=bot_archetype,
            auto_reset=False,
            seed=seed,
        )
        pol = policy_factory(seed)
        done_eps = 0
        while done_eps < episodes_per_seed:
            n_cur = min(batch, episodes_per_seed - done_eps)
            cfg_idx = np.array([(done_eps + j) % n_cfgs for j in range(batch)], dtype=np.int32)
            obs, _ = env.reset(config_indices=cfg_idx)
            pol.reset_episode(env)
            finished = np.zeros(batch, dtype=bool)
            ever_def_fov = np.zeros(batch, dtype=bool)
            ever_def_static = np.zeros(batch, dtype=bool)

            for _ in range(env.max_steps + 1):
                actions = pol.act(env, obs)
                obs, _, term, trunc, info = env.step(actions)
                _, _, _, def_sees_atk = env._compute_visibility()
                ever_def_fov |= np.any(def_sees_atk, axis=(1, 2))
                for b in range(batch):
                    if not finished[b]:
                        for d in range(2):
                            if env.def_hp[b, d] <= 0.0:
                                continue
                            dc = int(env.def_cell[b, d])
                            for a in range(2):
                                if env.atk_hp[b, a] > 0.0 and graph.vis_static[dc, int(env.atk_cell[b, a])]:
                                    ever_def_static[b] = True

                newly = (term | trunc) & (~finished)
                if np.any(newly):
                    for b in np.where(newly)[0]:
                        if b < n_cur:
                            total_eps += 1
                            if info["clock_expired"][b]:
                                total_timeouts += 1
                            if info["attacker_win"][b]:
                                total_wins += 1
                                if not ever_def_fov[b]:
                                    zero_fov_wins += 1
                                if not ever_def_static[b]:
                                    zero_static_wins += 1
                    finished |= term | trunc
                if np.all(finished[:n_cur]):
                    break
            done_eps += n_cur

    return {
        "episodes": total_eps,
        "wins": total_wins,
        "timeouts": total_timeouts,
        "zero_fov_wins": zero_fov_wins,
        "zero_static_wins": zero_static_wins,
        "timeout_rate": total_timeouts / max(total_eps, 1),
        "zero_fov_win_rate": zero_fov_wins / max(total_wins, 1),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    pools = generate_config_pools(graph)
    save_config_pools(pools, root / "configs")
    calib_cfgs = pools["calib"]
    print(f"Environment version: {ENV_VERSION} | calib pool size: {len(calib_cfgs)}")

    base_duel = DuelParams()
    policies = {
        "random_valid": lambda s: RandomValidPolicy(seed=s),
        "shortest_path_rush": lambda s: ShortestPathRushPolicy(seed=s),
        "good_scripted": lambda s: GoodScriptedAttackerPolicy(),
        "oracle_scripted": lambda s: OracleScriptedAttackerPolicy(),
    }

    main_results = {}
    print("\n=== 1. Calibration & Information Check on calib_configs (200 eps x 5 seeds) ===")
    for bot in ("camper", "patrol_and_peek"):
        print(f"\nDefender Bot: {bot}")
        bot_out = {}
        for pname, pfac in policies.items():
            r = eval_policy_on_pool(
                graph, calib_cfgs, pfac, bot, CALIB_SEEDS, episodes_per_seed=200, duel_params=base_duel
            )
            clean = {k: v for k, v in r.items() if k != "win_matrix"}
            bot_out[pname] = clean
            print(
                f"  {pname:20s} | WR={r['win_rate']*100:5.2f}% [{r['ci95'][0]*100:5.2f}, {r['ci95'][1]*100:5.2f}]"
                f" | dry/rd={r['dry_peek_deaths_per_round']:.3f} | peeks/rd={r['peeks_per_round']:.2f} | steps={r['mean_steps']:.1f}"
            )
        main_results[bot] = bot_out

    print("\n=== 2. +/- 20% Sensitivity Sweep on calib_configs (100 eps x 3 seeds) ===")
    sweep_params = [
        "base_damage",
        "holding_acc_mult",
        "moving_acc_mult",
        "first_spot_dmg_mult",
        "dry_entry_vuln_mult",
        "peek_exposure_mult",
    ]
    sweep_results = []
    sweep_seeds = CALIB_SEEDS[:3]
    all_ordered = True
    for bot in ("camper", "patrol_and_peek"):
        print(f"\nSensitivity Bot: {bot}")
        for field in sweep_params:
            base_val = getattr(base_duel, field)
            for factor, tag in [(0.8, "-20%"), (1.2, "+20%")]:
                mod_duel = dataclasses.replace(base_duel, **{field: float(base_val * factor)})
                wr_map = {}
                for pname in ("random_valid", "shortest_path_rush", "good_scripted"):
                    n_eps_sw = 32 if pname == "random_valid" else 96
                    rr = eval_policy_on_pool(
                        graph,
                        calib_cfgs,
                        policies[pname],
                        bot,
                        sweep_seeds,
                        episodes_per_seed=n_eps_sw,
                        duel_params=mod_duel,
                    )
                    wr_map[pname] = rr["win_rate"]
                ordered = (
                    wr_map["random_valid"] < wr_map["shortest_path_rush"] < wr_map["good_scripted"]
                )
                all_ordered &= ordered
                sweep_results.append(
                    {
                        "bot": bot,
                        "param": field,
                        "delta": tag,
                        "value": round(base_val * factor, 4),
                        "random_wr": wr_map["random_valid"],
                        "rush_wr": wr_map["shortest_path_rush"],
                        "good_wr": wr_map["good_scripted"],
                        "ordered": ordered,
                    }
                )
                print(
                    f"  {field:20s} {tag} ({base_val*factor:.3f}) -> "
                    f"Rand={wr_map['random_valid']*100:4.1f}% < Rush={wr_map['shortest_path_rush']*100:4.1f}% < Good={wr_map['good_scripted']*100:4.1f}% "
                    f"| {'OK' if ordered else 'FAIL'}"
                )

    print("\n=== 3. Exploit Scan on calib_configs ===")
    exploit_results = {}
    for bot in ("camper", "patrol_and_peek"):
        exploit_results[bot] = {}
        for pname in ("shortest_path_rush", "good_scripted"):
            ex = run_exploit_scan(
                graph, calib_cfgs, policies[pname], bot, CALIB_SEEDS[:3], episodes_per_seed=100
            )
            exploit_results[bot][pname] = ex
            print(
                f"  {bot:16s} | {pname:20s} | wins={ex['wins']}/{ex['episodes']} "
                f"| timeouts={ex['timeouts']} | zero_fov_wins={ex['zero_fov_wins']} | zero_static_wins={ex['zero_static_wins']}"
            )

    summary = {
        "env_version": ENV_VERSION,
        "all_sensitivity_ordered": all_ordered,
        "main_results": main_results,
        "sensitivity_sweep": sweep_results,
        "exploit_scan": exploit_results,
    }
    out_path = root / "outputs" / "calibration_protocol.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} | Sensitivity all_ordered={all_ordered}")


if __name__ == "__main__":
    main()
