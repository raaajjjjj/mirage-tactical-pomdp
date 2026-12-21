"""Collect zero-leakage trajectories on frozen env-v0.1.0, train InSimBelief MLP & GRU,
and benchmark NLL, Equal-Mass ECE, and inference speed vs. ExactGraphHMM.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate_baselines import EVAL_SEEDS, two_way_bootstrap_ci
from mirage_pomdp.belief_net import (
    InSimBeliefGRU,
    InSimBeliefMLP,
    ResidualGraphBelief,
    build_unseen_defender_targets,
    compute_masked_nll,
    compute_probs_from_logits,
    equal_mass_ece,
    extract_belief_inputs,
    get_team_vis_mask,
)
from mirage_pomdp.bots import GoodScriptedAttackerPolicy, RandomValidPolicy, ShortestPathRushPolicy
from mirage_pomdp.configs import ScenarioConfig, load_config_pool
from mirage_pomdp.env import ENV_VERSION, MirageTacticalEnv
from mirage_pomdp.graph import MirageGraph
from train_ppo import TRAIN_SEEDS, TUNE_SEEDS, build_model


def load_phase1_policies(root: Path, graph: MirageGraph, train_cfgs: list[ScenarioConfig]) -> list[torch.nn.Module]:
    dummy = MirageTacticalEnv(graph, train_cfgs, num_envs=1, bot_archetype="camper", use_hmm=True)
    models = []
    for s in TRAIN_SEEDS:
        ckpt = root / "checkpoints" / f"ppo_mlp_hmm_seed{s}.pt"
        if not ckpt.exists():
            continue
        m = build_model(
            "ppo_mlp_hmm", dummy.actor_obs_dim, dummy.oracle_obs_dim, dummy.num_actions, dummy.max_deg, 256
        )
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        models.append(m)
    return models


def collect_episodes(
    graph: MirageGraph,
    configs: list[ScenarioConfig],
    bot_archetype: str,
    seeds: list[int],
    episodes_per_seed: int,
    ppo_policies: list[torch.nn.Module],
    diverse: bool = True,
) -> dict[str, np.ndarray]:
    """Collect episode sequences [E, T_max, ...] from frozen env-v0.1.0 without altering env."""
    batch = min(32, episodes_per_seed)
    n_cfgs = len(configs)
    tmp_env = MirageTacticalEnv(graph, configs, num_envs=1, bot_archetype=bot_archetype, use_hmm=True)
    T_max = tmp_env.max_steps + 1
    N = graph.num_cells
    in_dim = 89 + 2 * N  # 413

    obs_all, vis_all, tgt_all, valid_all, hmm_all = [], [], [], [], []
    cfg_ids, seed_ids = [], []

    for s_i, seed in enumerate(seeds):
        env = MirageTacticalEnv(
            graph=graph,
            configs=configs,
            num_envs=batch,
            bot_archetype=bot_archetype,
            use_hmm=True,
            auto_reset=False,
            seed=seed,
        )
        rng = np.random.default_rng(seed + 777)
        good_pol = GoodScriptedAttackerPolicy()
        rush_pol = ShortestPathRushPolicy(seed=seed + 11)
        rand_pol = RandomValidPolicy(seed=seed + 22)
        ppo = ppo_policies[s_i % len(ppo_policies)] if ppo_policies else None

        done_eps = 0
        while done_eps < episodes_per_seed:
            n_cur = min(batch, episodes_per_seed - done_eps)
            cfg_idx = np.array([(done_eps + j) % n_cfgs for j in range(batch)], dtype=np.int32)
            obs, _ = env.reset(config_indices=cfg_idx)
            good_pol.reset_episode(env)

            # Mix policies per batch row so belief models do not collapse to 1 deterministic path
            row_mode = rng.integers(0, 4, size=batch) if diverse else np.zeros(batch, dtype=np.int64)
            if ppo is None:
                row_mode = np.where(row_mode < 2, 2, row_mode)

            ep_obs = np.zeros((batch, T_max, in_dim), dtype=np.float32)
            ep_vis = np.zeros((batch, T_max, N), dtype=bool)
            ep_tgt = np.zeros((batch, T_max, N), dtype=np.float32)
            ep_valid = np.zeros((batch, T_max), dtype=bool)
            ep_hmm = np.zeros((batch, T_max, N), dtype=np.float32)
            finished = np.zeros(batch, dtype=bool)

            for t in range(T_max):
                ao = obs["actor_obs"]  # [B, 2, 575]
                ao0 = ao[:, 0]
                x0 = extract_belief_inputs(ao0, 89, N)
                vis0 = get_team_vis_mask(ao0, 89, N)
                hmm0 = ao0[:, 89 + 2 * N : 89 + 3 * N]
                tgt, has_t = build_unseen_defender_targets(env.def_cell, env.def_hp, vis0, N)

                active = ~finished
                ep_obs[active, t] = x0[active]
                ep_vis[active, t] = vis0[active]
                ep_tgt[active, t] = tgt[active]
                ep_hmm[active, t] = hmm0[active]
                ep_valid[active, t] = has_t[active]

                if np.all(finished[:n_cur]):
                    break

                with torch.no_grad():
                    if ppo is not None:
                        act_ppo, _, _, _, _ = ppo.get_action_and_value(
                            torch.from_numpy(ao),
                            torch.from_numpy(obs["oracle_obs"]),
                            torch.from_numpy(obs["action_mask"]),
                            deterministic=False,
                        )
                        act_ppo_np = act_ppo.numpy()
                    else:
                        act_ppo_np = np.zeros((batch, 2), dtype=np.int32)

                act_good = good_pol.act(env, obs)
                act_rush = rush_pol.act(env, obs)
                act_rand = rand_pol.act(env, obs)

                actions = np.where(
                    (row_mode[:, None] <= 1),
                    act_ppo_np,
                    np.where(
                        row_mode[:, None] == 2,
                        act_good,
                        np.where(rng.random((batch, 2)) < 0.55, act_rush, act_rand),
                    ),
                )
                obs, _, term, trunc, _ = env.step(actions)
                finished |= term | trunc

            obs_all.append(ep_obs[:n_cur])
            vis_all.append(ep_vis[:n_cur])
            tgt_all.append(ep_tgt[:n_cur])
            valid_all.append(ep_valid[:n_cur])
            hmm_all.append(ep_hmm[:n_cur])
            cfg_ids.append(cfg_idx[:n_cur])
            seed_ids.append(np.full(n_cur, s_i, dtype=np.int32))
            done_eps += n_cur

    return {
        "obs": np.concatenate(obs_all, axis=0),
        "vis": np.concatenate(vis_all, axis=0),
        "tgt": np.concatenate(tgt_all, axis=0),
        "valid": np.concatenate(valid_all, axis=0),
        "hmm": np.concatenate(hmm_all, axis=0),
        "cfg_idx": np.concatenate(cfg_ids, axis=0),
        "seed_idx": np.concatenate(seed_ids, axis=0),
    }


def merge_datasets(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def eval_logits_on_dataset(
    model: torch.nn.Module,
    ds: dict[str, np.ndarray],
    kind: str,
    device: torch.device,
    temperature: float = 1.0,
    n_seeds: int = 5,
    n_cfgs: int = 20,
) -> dict:
    model.eval()
    obs_np, vis_np, tgt_np, valid_np = ds["obs"], ds["vis"], ds["tgt"], ds["valid"]
    E, T = obs_np.shape[:2]
    bs = 128
    probs_all = np.zeros_like(tgt_np)
    nll_all = np.zeros((E, T), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, E, bs):
            end = min(E, start + bs)
            xb = torch.from_numpy(obs_np[start:end]).to(device)  # [b, T, D]
            vb = torch.from_numpy(vis_np[start:end]).to(device)
            yb = torch.from_numpy(tgt_np[start:end]).to(device)
            if kind == "gru":
                logits, _ = model.forward_sequence(xb.transpose(0, 1))
                logits = logits.transpose(0, 1)
            elif kind == "residual":
                hb = torch.from_numpy(ds["hmm"][start:end]).to(device)
                logits = model(xb, hb, vb)
            else:
                logits = model(xb)
            nll_b = compute_masked_nll(logits, yb, vb, temperature=temperature)
            prob_b = compute_probs_from_logits(logits, vb, temperature=temperature)
            nll_all[start:end] = nll_b.cpu().numpy()
            probs_all[start:end] = prob_b.cpu().numpy()

    return summarize_belief_predictions(probs_all, nll_all, ds, n_seeds=n_seeds, n_cfgs=n_cfgs)


def summarize_belief_predictions(
    probs_all: np.ndarray,
    nll_all: np.ndarray,
    ds: dict[str, np.ndarray],
    n_seeds: int = 5,
    n_cfgs: int = 20,
) -> dict:
    valid = ds["valid"]
    tgt = ds["tgt"]
    vis = ds["vis"]
    cfg_idx = ds["cfg_idx"]
    seed_idx = ds["seed_idx"]

    # Seed x config NLL matrix for hierarchical two-axis CI
    nll_mat = np.zeros((n_seeds, n_cfgs), dtype=np.float64)
    for s in range(n_seeds):
        for c in range(n_cfgs):
            m = valid & (seed_idx[:, None] == s) & (cfg_idx[:, None] == c)
            nll_mat[s, c] = float(nll_all[m].mean()) if np.any(m) else 0.0
    nll_mean, nll_lo, nll_hi = two_way_bootstrap_ci(nll_mat)

    p_v = probs_all[valid]
    y_v = tgt[valid]
    allowed_v = ~vis[valid]

    top1_pred = np.argmax(p_v, axis=-1)
    row_i = np.arange(len(top1_pred))
    top1_acc = float(np.mean(y_v[row_i, top1_pred] > 0.0))

    top5_idx = np.argpartition(p_v, -5, axis=-1)[:, -5:]
    top5_mass = np.take_along_axis(y_v, top5_idx, axis=-1).sum(axis=-1)
    top5_hit = float(np.mean(top5_mass > 0.0))

    ece = equal_mass_ece(p_v, y_v, allowed_v, n_bins=10)
    return {
        "nll": float(nll_all[valid].mean()),
        "nll_ci95": [nll_lo, nll_hi],
        "nll_mat": nll_mat,
        "ece": ece,
        "top1_acc": top1_acc,
        "top5_hit": top5_hit,
        "n_valid_steps": int(valid.sum()),
    }


def eval_hmm_and_uniform(ds: dict[str, np.ndarray], eps: float = 1e-6, n_seeds: int = 5, n_cfgs: int = 20) -> tuple[dict, dict]:
    vis = ds["vis"]
    tgt = ds["tgt"]
    hmm = ds["hmm"]
    allowed = (~vis).astype(np.float32)
    unif = allowed / np.maximum(allowed.sum(axis=-1, keepdims=True), 1.0)
    unif_nll = -(tgt * np.log(np.clip(unif, 1e-12, 1.0))).sum(axis=-1)

    hmm_safe = (1.0 - eps) * (hmm * allowed) + eps * unif
    hmm_safe = hmm_safe / np.maximum(hmm_safe.sum(axis=-1, keepdims=True), 1e-12)
    hmm_nll = -(tgt * np.log(np.clip(hmm_safe, 1e-12, 1.0))).sum(axis=-1)

    raw_zero_misses = int(np.sum((hmm[ds["valid"]] * tgt[ds["valid"]]).sum(axis=-1) <= 1e-9))

    r_unif = summarize_belief_predictions(unif, unif_nll, ds, n_seeds=n_seeds, n_cfgs=n_cfgs)
    r_hmm = summarize_belief_predictions(hmm_safe, hmm_nll, ds, n_seeds=n_seeds, n_cfgs=n_cfgs)
    r_hmm["raw_zero_miss_steps"] = raw_zero_misses
    r_hmm["eps_smooth"] = eps
    return r_unif, r_hmm


def fit_temperature(model: torch.nn.Module, tune_ds: dict[str, np.ndarray], kind: str, device: torch.device) -> float:
    model.eval()
    xb = torch.from_numpy(tune_ds["obs"]).to(device)
    vb = torch.from_numpy(tune_ds["vis"]).to(device)
    yb = torch.from_numpy(tune_ds["tgt"]).to(device)
    hb = torch.from_numpy(tune_ds["hmm"]).to(device)
    mask = torch.from_numpy(tune_ds["valid"]).to(device)
    with torch.no_grad():
        if kind == "gru":
            outs = []
            for s in range(0, xb.shape[0], 128):
                l_b, _ = model.forward_sequence(xb[s : s + 128].transpose(0, 1))
                outs.append(l_b.transpose(0, 1))
            logits = torch.cat(outs, dim=0)[mask]
        elif kind == "residual":
            logits = model(xb, hb, vb)[mask]
        else:
            logits = model(xb)[mask]
    vis_m = vb[mask]
    y_m = yb[mask]

    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.6, 2.2, 33):
        nll = float(compute_masked_nll(logits, y_m, vis_m, temperature=float(t)).mean().item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def train_belief_model(
    kind: str,
    train_ds: dict[str, np.ndarray],
    tune_ds: dict[str, np.ndarray],
    seed: int,
    device: torch.device,
    epochs: int = 35,
) -> tuple[torch.nn.Module, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    is_gru = kind == "gru"
    in_dim = train_ds["obs"].shape[-1]
    if is_gru:
        model: torch.nn.Module = InSimBeliefGRU(in_dim=in_dim, num_cells=162, hidden_dim=256)
    elif kind == "residual":
        model = ResidualGraphBelief(in_dim=in_dim, num_cells=162, hidden_dim=128)
    else:
        model = InSimBeliefMLP(in_dim=in_dim, num_cells=162, hidden_dim=256)
    model = model.to(device)
    wd = 2e-3 if kind == "residual" else 2e-4
    lr = 4e-4 if kind == "residual" else 8e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    E = train_ds["obs"].shape[0]
    bs = 64 if is_gru else 128
    best_state = None
    best_val = float("inf")

    tx = torch.from_numpy(tune_ds["obs"]).to(device)
    tv = torch.from_numpy(tune_ds["vis"]).to(device)
    ty = torch.from_numpy(tune_ds["tgt"]).to(device)
    th = torch.from_numpy(tune_ds["hmm"]).to(device)
    tm = torch.from_numpy(tune_ds["valid"]).to(device)

    for _ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(E)
        for s in range(0, E, bs):
            idx = perm[s : s + bs]
            xb = torch.from_numpy(train_ds["obs"][idx]).to(device)
            vb = torch.from_numpy(train_ds["vis"][idx]).to(device)
            yb = torch.from_numpy(train_ds["tgt"][idx]).to(device)
            mb = torch.from_numpy(train_ds["valid"][idx]).to(device)
            if not torch.any(mb):
                continue

            if kind == "gru":
                logits, _ = model.forward_sequence(xb.transpose(0, 1))
                logits = logits.transpose(0, 1)
            elif kind == "residual":
                hb = torch.from_numpy(train_ds["hmm"][idx]).to(device)
                logits = model(xb, hb, vb)
            else:
                logits = model(xb)
            nll_map = compute_masked_nll(logits, yb, vb, temperature=1.0)
            loss = nll_map[mb].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            if is_gru:
                outs = []
                for ss in range(0, tx.shape[0], 128):
                    l_b, _ = model.forward_sequence(tx[ss : ss + 128].transpose(0, 1))
                    outs.append(l_b.transpose(0, 1))
                v_logits = torch.cat(outs, dim=0)
            elif kind == "residual":
                v_logits = model(tx, th, tv)
            else:
                v_logits = model(tx)
            val_nll = float(compute_masked_nll(v_logits[tm], ty[tm], tv[tm]).mean().item())
        if val_nll < best_val:
            best_val = val_nll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    temp = fit_temperature(model, tune_ds, kind=kind, device=device)
    return model, temp, best_val


def benchmark_step_sps(model: torch.nn.Module, kind: str, batch: int = 32, n_iters: int = 500) -> float:
    m_cpu = model.to(torch.device("cpu")).eval()
    x = torch.randn(batch, 413)
    vis = torch.zeros(batch, 162, dtype=torch.bool)
    hmm = torch.full((batch, 162), 1.0 / 162.0)
    h = m_cpu.initial_hidden(batch, torch.device("cpu")) if kind == "gru" else None
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(n_iters):
            if kind == "gru":
                logits, h = m_cpu.step(x, h)
            elif kind == "residual":
                logits = m_cpu(x, hmm, vis)
            else:
                logits = m_cpu(x)
            _ = compute_probs_from_logits(logits, vis)
    dt = time.perf_counter() - t0
    return (n_iters * batch) / max(dt, 1e-6)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    graph = MirageGraph.load(root / "data" / "mirage_graph.json")
    train_cfgs = load_config_pool(root / "configs" / "train_configs.json")
    tune_cfgs = load_config_pool(root / "configs" / "tune_configs.json")
    eval_cfgs = load_config_pool(root / "configs" / "eval_configs.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 2A In-Sim Belief Benchmark | ENV={ENV_VERSION} | device={device}", flush=True)

    ppo_pols = load_phase1_policies(root, graph, train_cfgs)
    print(f"Loaded {len(ppo_pols)} Phase-1 PPO policies for mixed trajectory collection.", flush=True)

    t0 = time.perf_counter()
    tr_c = collect_episodes(graph, train_cfgs, "camper", TRAIN_SEEDS[:4], 200, ppo_pols, diverse=True)
    tr_p = collect_episodes(graph, train_cfgs, "patrol_and_peek", TRAIN_SEEDS[:4], 200, ppo_pols, diverse=True)
    train_ds = merge_datasets([tr_c, tr_p])

    tu_c = collect_episodes(graph, tune_cfgs, "camper", TUNE_SEEDS[:3], 80, ppo_pols, diverse=True)
    tu_p = collect_episodes(graph, tune_cfgs, "patrol_and_peek", TUNE_SEEDS[:3], 80, ppo_pols, diverse=True)
    tune_ds = merge_datasets([tu_c, tu_p])

    eval_bots = {}
    for bot in ("camper", "patrol_and_peek", "aggressive_rusher"):
        eval_bots[bot] = collect_episodes(graph, eval_cfgs, bot, EVAL_SEEDS, 100, ppo_pols, diverse=True)
    print(
        f"Collected train={train_ds['obs'].shape[0]} eps ({int(train_ds['valid'].sum())} steps), "
        f"tune={tune_ds['obs'].shape[0]} eps, eval=500 eps/bot in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Tune Laplace epsilon smoothing for ExactGraphHMM strictly on tune_ds (fair comparison!)
    best_eps, best_hmm_tune_nll = 1e-4, float("inf")
    for eps in (1e-6, 1e-4, 1e-3, 5e-3, 1e-2, 3e-2, 5e-2, 0.1):
        _, h_rep = eval_hmm_and_uniform(tune_ds, eps=eps, n_seeds=3, n_cfgs=len(tune_cfgs))
        if h_rep["nll"] < best_hmm_tune_nll:
            best_hmm_tune_nll = h_rep["nll"]
            best_eps = eps
    print(f"Tuned ExactGraphHMM smoothing strictly on tune_configs: eps={best_eps} (tune NLL={best_hmm_tune_nll:.4f})", flush=True)

    # Evaluate Uniform & ExactGraphHMM (Raw + Tune-Smoothed) on eval_bots
    report: dict = {"env_version": ENV_VERSION, "hmm_tuned_eps": best_eps, "bots": {}, "sps": {}}
    hmm_raw_cache = {}
    hmm_smooth_cache = {}
    for bot, eds in eval_bots.items():
        u_rep, h_raw = eval_hmm_and_uniform(eds, eps=1e-6, n_seeds=5, n_cfgs=len(eval_cfgs))
        _, h_smooth = eval_hmm_and_uniform(eds, eps=best_eps, n_seeds=5, n_cfgs=len(eval_cfgs))
        hmm_raw_cache[bot] = h_raw
        hmm_smooth_cache[bot] = h_smooth
        report["bots"][bot] = {
            "UniformUnseen": {k: v for k, v in u_rep.items() if k != "nll_mat"},
            "ExactGraphHMM_Raw": {k: v for k, v in h_raw.items() if k != "nll_mat"},
            "ExactGraphHMM_Smoothed": {k: v for k, v in h_smooth.items() if k != "nll_mat"},
        }

    # Train InSimBeliefMLP and InSimBeliefGRU across 3 seeds
    ckpt_dir = root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trained_models: dict[str, list[tuple[torch.nn.Module, float]]] = {"mlp": [], "gru": [], "residual": []}
    key_map = {"mlp": "InSimBeliefMLP", "gru": "InSimBeliefGRU", "residual": "ResidualGraphBelief"}
    for kind in ("mlp", "gru", "residual"):
        temps = []
        for s in TRAIN_SEEDS[:3]:
            m, temp, val_nll = train_belief_model(kind, train_ds, tune_ds, seed=s, device=device, epochs=35)
            torch.save({"state_dict": m.state_dict(), "temperature": temp}, ckpt_dir / f"belief_{kind}_seed{s}.pt")
            trained_models[kind].append((m, temp))
            temps.append(temp)
            print(f"  Trained belief_{kind} seed={s} | tune best NLL={val_nll:.4f} | T={temp:.2f}", flush=True)

        # Also benchmark single-core CPU inference SPS (for PPO rollout planning)
        torch.set_num_threads(1)
        sps = benchmark_step_sps(trained_models[kind][0][0], kind=kind)
        trained_models[kind][0][0].to(device)
        m_key = key_map[kind]
        report["sps"][m_key] = float(sps)
        print(f"  CPU B=32 inference throughput for {m_key}: {sps:,.0f} steps/sec", flush=True)

        # Evaluate across bots and train pool (for Gen Gap)
        tr_nlls = []
        for m, temp in trained_models[kind]:
            tr_r = eval_logits_on_dataset(m, train_ds, kind=kind, device=device, temperature=temp, n_seeds=4, n_cfgs=len(train_cfgs))
            tr_nlls.append(tr_r["nll"])
        mean_tr_nll = float(np.mean(tr_nlls))

        for bot, eds in eval_bots.items():
            seed_mats = []
            nlls, eces, t1s, t5s = [], [], [], []
            for m, temp in trained_models[kind]:
                r = eval_logits_on_dataset(m, eds, kind=kind, device=device, temperature=temp, n_seeds=5, n_cfgs=len(eval_cfgs))
                seed_mats.append(r["nll_mat"])
                nlls.append(r["nll"])
                eces.append(r["ece"])
                t1s.append(r["top1_acc"])
                t5s.append(r["top5_hit"])
            # Aggregate across the 3 model seeds before 2-way bootstrap over eval_seeds x eval_configs
            agg_mat = np.mean(np.stack(seed_mats, axis=0), axis=0)
            mu_nll, lo, hi = two_way_bootstrap_ci(agg_mat)
            diff_hmm = two_way_bootstrap_ci(agg_mat - hmm_smooth_cache[bot]["nll_mat"])
            report["bots"][bot][m_key] = {
                "nll": float(np.mean(nlls)),
                "nll_ci95": [lo, hi],
                "ece": float(np.mean(eces)),
                "top1_acc": float(np.mean(t1s)),
                "top5_hit": float(np.mean(t5s)),
                "train_nll": mean_tr_nll,
                "gen_gap": float(np.mean(nlls)) - mean_tr_nll,
                "diff_nll_vs_smoothed_hmm": list(diff_hmm),
                "mean_temp": float(np.mean(temps)),
            }

    out_json = root / "outputs" / "belief_eval_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== HELD-OUT EVAL SUMMARY (eval_configs × 5 EVAL_SEEDS) ===")
    for bot in ("camper", "patrol_and_peek", "aggressive_rusher"):
        print(f"\n[{bot}]")
        for mname, d in report["bots"][bot].items():
            extra = ""
            if "diff_nll_vs_smoothed_hmm" in d:
                df = d["diff_nll_vs_smoothed_hmm"]
                extra = f" | dHMM={df[0]:+.4f} [{df[1]:+.4f},{df[2]:+.4f}]"
            print(
                f"  {mname:24s}: NLL={d['nll']:.4f} [{d['nll_ci95'][0]:.4f},{d['nll_ci95'][1]:.4f}] "
                f"| ECE={d['ece']:.5f} | Top1={d['top1_acc']*100:4.1f}% | Top5={d['top5_hit']*100:4.1f}%{extra}",
                flush=True,
            )

    # Render clean comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    bots = ["camper", "patrol_and_peek", "aggressive_rusher"]
    bot_lbls = ["Camper (Held-Out)", "Patrol-and-Peek", "Aggressive Rusher\n(Unseen Archetype)"]
    models_plot = [
        ("UniformUnseen", "Uniform Unseen", "#94a3b8"),
        ("ExactGraphHMM_Smoothed", "Exact Graph HMM (Smoothed)", "#0284c7"),
        ("InSimBeliefMLP", "InSimBeliefMLP", "#f59e0b"),
        ("InSimBeliefGRU", "InSimBeliefGRU", "#059669"),
        ("ResidualGraphBelief", "ResidualGraphBelief (HMM+Net)", "#7c3aed"),
    ]
    x = np.arange(len(bots))
    w = 0.16
    for i, (mk, lbl, col) in enumerate(models_plot):
        vals = [report["bots"][b][mk]["nll"] for b in bots]
        lo_e = [max(0.0, vals[j] - report["bots"][b][mk]["nll_ci95"][0]) for j, b in enumerate(bots)]
        hi_e = [max(0.0, report["bots"][b][mk]["nll_ci95"][1] - vals[j]) for j, b in enumerate(bots)]
        axes[0].bar(x + (i - 2.0) * w, vals, width=w, yerr=[lo_e, hi_e], capsize=2.0, color=col, label=lbl, alpha=0.92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bot_lbls, fontweight="bold")
    axes[0].set_ylabel("Held-Out Unseen-Defender NLL (Lower Better)")
    axes[0].set_title("Unseen-Enemy NLL on eval_configs (95% 2-Axis CI)", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.3)

    for i, (mk, lbl, col) in enumerate(models_plot):
        eces = [report["bots"][b][mk]["ece"] for b in bots]
        axes[1].bar(x + (i - 2.0) * w, eces, width=w, color=col, label=lbl, alpha=0.92)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bot_lbls, fontweight="bold")
    axes[1].set_ylabel("Equal-Mass ECE (Lower Better)")
    axes[1].set_title("Calibration Error Across Defender Archetypes", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout(pad=1.5)
    fig.savefig(root / "outputs" / "belief_comparison.png", dpi=180)
    print(f"Saved report to {out_json} and plot to outputs/belief_comparison.png")


if __name__ == "__main__":
    main()
