"""Generate Phase-1 Gate summary report (Markdown) and publication figure (PNG) from frozen JSON."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "outputs" / "phase1_gate_report.json").read_text(encoding="utf-8"))

    models = report["models"]
    baselines = report["baselines"]
    curves = report["learning_curves"]

    # Print exact verification table
    print(f"ENV={report['env_version']} | commit={report['git_commit'][:8]} | ts={report['hyperparams']['total_timesteps']}")
    for bot in ("camper", "patrol_and_peek", "aggressive_rusher"):
        print(f"\n--- {bot} ---")
        for bn, b in baselines[bot].items():
            print(
                f"  {bn:18s}: wr={b['win_rate']*100:5.2f}% [{b['ci95'][0]*100:5.2f}, {b['ci95'][1]*100:5.2f}] | dry={b['dry_peek_deaths_per_round']:.3f}"
            )
        for mn in ("ppo_mlp_nohmm", "ppo_gru_hmm", "ppo_mlp_hmm", "ppo_oracle"):
            m = models[mn][bot]
            dr = m["diff_vs_random"]
            du = m["diff_vs_rush"]
            print(
                f"  {mn:18s}: wr={m['eval_win_rate']*100:5.2f}% [{m['eval_ci95'][0]*100:5.2f}, {m['eval_ci95'][1]*100:5.2f}] "
                f"I={m['interp_win_rate']*100:5.2f}% E={m['extrap_win_rate']*100:5.2f}% gap={m['generalization_gap']*100:+5.2f}% "
                f"dry={m['dry_peek_deaths_per_round']:.3f} pk={m['peeks_per_round']:.2f} "
                f"dRand=[{dr[1]*100:+5.2f},{dr[2]*100:+5.2f}] dRush=[{du[1]*100:+5.2f},{du[2]*100:+5.2f}]"
            )

    # Create clean 2-panel figure (light high-contrast for paper + portfolio cards)
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Held-out Win Rates vs Camper & Patrol-and-Peek
    labels = [
        "Random-Valid",
        "Shortest Rush",
        "MLP (No HMM)",
        "GRU (HMM)",
        "MLP (HMM)",
        "Good Scripted",
        "PPO-Oracle",
    ]
    camper_vals, camper_lo, camper_hi = [], [], []
    patrol_vals, patrol_lo, patrol_hi = [], [], []

    def _pull(bot: str, key: str):
        if key in baselines[bot]:
            d = baselines[bot][key]
            return d["win_rate"] * 100.0, d["ci95"][0] * 100.0, d["ci95"][1] * 100.0
        d = models[key][bot]
        return d["eval_win_rate"] * 100.0, d["eval_ci95"][0] * 100.0, d["eval_ci95"][1] * 100.0

    keys = [
        "random_valid",
        "shortest_path_rush",
        "ppo_mlp_nohmm",
        "ppo_gru_hmm",
        "ppo_mlp_hmm",
        "good_scripted",
        "ppo_oracle",
    ]
    for k in keys:
        v, lo, hi = _pull("camper", k)
        camper_vals.append(v); camper_lo.append(max(0.0, v - lo)); camper_hi.append(max(0.0, hi - v))
        v, lo, hi = _pull("patrol_and_peek", k)
        patrol_vals.append(v); patrol_lo.append(max(0.0, v - lo)); patrol_hi.append(max(0.0, hi - v))

    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(
        y + h / 2, camper_vals, height=h, xerr=[camper_lo, camper_hi],
        color="#2563eb", alpha=0.90, capsize=2.5, error_kw={"elinewidth": 1.1, "ecolor": "#1e3a8a"},
        label="vs. Camper",
    )
    ax1.barh(
        y - h / 2, patrol_vals, height=h, xerr=[patrol_lo, patrol_hi],
        color="#059669", alpha=0.88, capsize=2.5, error_kw={"elinewidth": 1.1, "ecolor": "#064e3b"},
        label="vs. Patrol-and-Peek",
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontweight="semibold")
    ax1.set_xlim(0, 102)
    ax1.set_xlabel("Held-Out Attacker Win Rate (%) · 95% Two-Axis Bootstrap CI")
    ax1.set_title("Phase-1 Gate Held-Out Performance (5 Seeds × 500 Eps)", fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)
    for i, (cv, pv) in enumerate(zip(camper_vals, patrol_vals)):
        ax1.text(min(cv + camper_hi[i] + 1.4, 96), i + h / 2, f"{cv:.1f}%", va="center", fontsize=7.8, color="#1e3a8a")
        ax1.text(min(pv + patrol_hi[i] + 1.4, 96), i - h / 2, f"{pv:.1f}%", va="center", fontsize=7.8, color="#065f46")

    # Panel B: 5-Seed Learning Curves over 350k timesteps
    style_map = {
        "ppo_oracle": ("PPO-Oracle (Upper Bound)", "#0284c7", "-"),
        "ppo_mlp_hmm": ("PPO-MLP (HMM Belief)", "#059669", "-"),
        "ppo_gru_hmm": ("PPO-GRU (HMM Belief)", "#7c3aed", "--"),
        "ppo_mlp_nohmm": ("PPO-MLP (No HMM)", "#d97706", "-."),
    }
    for var, (lbl, col, ls) in style_map.items():
        seed_rows = curves[var]
        xs = np.array([pt["timesteps"] / 1000.0 for pt in seed_rows[0]["curve"]])
        ys = np.array([[pt["win_rate"] * 100.0 for pt in sr["curve"]] for sr in seed_rows])
        mean_y = ys.mean(axis=0)
        std_y = ys.std(axis=0)
        ax2.plot(xs, mean_y, label=lbl, color=col, linestyle=ls, linewidth=2.1)
        ax2.fill_between(xs, np.clip(mean_y - std_y, 0, 100), np.clip(mean_y + std_y, 0, 100), color=col, alpha=0.14)

    ax2.set_xlim(16, 355)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Training Timesteps (Thousands, Mixed Camper/Patrol Pool)")
    ax2.set_ylabel("Rolling Train Win Rate (% ± 1 SD across 5 Seeds)")
    ax2.set_title("5-Seed Learning Curves (env-v0.1.0, H=256)", fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout(pad=1.6)
    out_fig = root / "outputs" / "phase1_gate_results.png"
    fig.savefig(out_fig, dpi=180)
    print(f"\nSaved figure: {out_fig}")


if __name__ == "__main__":
    main()
