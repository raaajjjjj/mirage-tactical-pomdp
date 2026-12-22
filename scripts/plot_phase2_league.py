"""Generate Phase-2 League summary report (Markdown) and 2-panel publication figure (PNG)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "outputs" / "phase2_league_report.json").read_text(encoding="utf-8"))
    mat = report["matrix"]
    checks = report["gate_checks"]

    atk_order = [
        ("random_valid", "Random-Valid"),
        ("shortest_path_rush", "Shortest Rush"),
        ("ppo_atk_gen0", "PPO-Atk Gen0"),
        ("ppo_atk_gen2", "PPO-Atk Gen2 (League)"),
        ("good_scripted", "Good Scripted"),
        ("ppo_oracle", "PPO-Oracle (Upper)"),
    ]
    def_order = [
        ("camper", "Camper"),
        ("patrol_and_peek", "Patrol &\nPeek"),
        ("ppo_def_gen1", "PPO-Def\nGen1"),
        ("ppo_def_gen3", "PPO-Def\nGen3"),
        ("aggressive_rusher", "Aggr. Rusher\n(OOD)"),
    ]

    # Build Markdown summary report directly from JSON
    lines = [
        "# Phase-2 League Evaluation Report (`env-v0.2.1`)",
        "",
        f"- **Env Version:** `{report['env_version']}` (`fuse_ticks=16`, `defuse_ticks=5`, halfway checkpoint, simultaneous stepping)",
        f"- **Git Commit:** `{report['git_commit'][:8]}`",
        f"- **Phase-2 Gate PASS:** `{report['phase2_pass']}`",
        "",
        "## Round-Robin Cross-Play Matrix (Held-Out `eval_configs` × 5 Seeds × 500 Eps)",
        "",
        "| Attacker \\ Defender | " + " | ".join(dlabel.replace("\n", " ") for _, dlabel in def_order) + " |",
        "|---|" + "|".join("---" for _ in def_order) + "|",
    ]
    for ak, alabel in atk_order:
        row_cells = []
        for dk, _ in def_order:
            c = mat[ak][dk]
            row_cells.append(
                f"**{c['atk_win_rate']*100:.1f}%** `[{c['atk_ci95'][0]*100:.1f}, {c['atk_ci95'][1]*100:.1f}]` (pl {c['plant_rate']*100:.0f}%, def|pl {c['defuse_given_plant']*100:.0f}%)"
            )
        lines.append(f"| {alabel} | " + " | ".join(row_cells) + " |")

    lines.extend(["", "## Key Generalization, Interp vs Extrap & Gate Differences", ""])
    for name, ci in checks.items():
        if isinstance(ci, list):
            lines.append(f"- `{name}`: **{ci[0]*100:+.2f}%** `[{ci[1]*100:+.2f}%, {ci[2]*100:+.2f}%]`")
        else:
            lines.append(f"- `{name}`: `{ci}`")

    lines.extend(["", "## Attacker PPO Diagnostics (`eval_configs` vs `train_configs`)", ""])
    for ak in ("ppo_atk_gen0", "ppo_atk_gen2", "ppo_oracle"):
        for dk, dlabel in def_order:
            c = mat[ak][dk]
            lines.append(
                f"- `{ak}` vs `{dk}` ({dlabel.replace(chr(10), ' ')}): Eval **{c['atk_win_rate']*100:.2f}%** "
                f"(Interp {c['interp_atk_wr']*100:.1f}%, Extrap {c['extrap_atk_wr']*100:.1f}%), "
                f"Train {c.get('train_atk_wr', 0.0)*100:.1f}%, GenGap {c.get('gen_gap', 0.0)*100:+.1f}%, "
                f"Dry/rd {c['atk_dry_deaths_per_round']:.3f}, Peeks/rd {c['atk_peeks_per_round']:.2f}"
            )

    md_path = root / "outputs" / "PHASE2_SUMMARY.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build 2-panel publication figure
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    grid = np.array([[mat[ak][dk]["atk_win_rate"] * 100.0 for dk, _ in def_order] for ak, _ in atk_order])
    im = ax1.imshow(grid, cmap="RdYlBu_r", vmin=0.0, vmax=100.0, aspect="auto")
    ax1.set_xticks(np.arange(len(def_order)))
    ax1.set_xticklabels([dlabel for _, dlabel in def_order], fontweight="semibold", fontsize=8.8)
    ax1.set_yticks(np.arange(len(atk_order)))
    ax1.set_yticklabels([alabel for _, alabel in atk_order], fontweight="semibold", fontsize=9.0)
    ax1.set_title("Round-Robin Attacker Win Rate (%) · Held-Out Eval Pool", fontweight="bold", pad=10)
    for i, (ak, _) in enumerate(atk_order):
        for j, (dk, _) in enumerate(def_order):
            c = mat[ak][dk]
            v = c["atk_win_rate"] * 100.0
            lo, hi = c["atk_ci95"][0] * 100.0, c["atk_ci95"][1] * 100.0
            txt_col = "#ffffff" if (v > 72.0 or v < 24.0) else "#0f172a"
            ax1.text(
                j, i, f"{v:.1f}%\n[{lo:.0f},{hi:.0f}]",
                ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold",
            )
    fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03, label="Attacker Win Rate (%)")

    # Panel B: Defender Win Rate comparison (Camper vs Patrol vs PPO-Def Gen1) against Good & Gen0 & Gen2
    matchups = [
        ("vs. Good\nScripted", "good_scripted"),
        ("vs. PPO-Atk\nGen0", "ppo_atk_gen0"),
        ("vs. PPO-Atk\nGen2", "ppo_atk_gen2"),
        ("vs. Shortest\nRush", "shortest_path_rush"),
    ]
    def_bars = [
        ("camper", "Camper (Scripted)", "#64748b"),
        ("patrol_and_peek", "Patrol & Peek", "#059669"),
        ("ppo_def_gen3", "PPO-Def Gen3 (League)", "#2563eb"),
    ]
    x = np.arange(len(matchups))
    w = 0.25
    for idx_b, (dk, dname, col) in enumerate(def_bars):
        vals, lo_e, hi_e = [], [], []
        for _, ak in matchups:
            c = mat[ak][dk]
            v = c["def_win_rate"] * 100.0
            lo = c["def_ci95"][0] * 100.0
            hi = c["def_ci95"][1] * 100.0
            vals.append(v)
            lo_e.append(max(0.0, v - lo))
            hi_e.append(max(0.0, hi - v))
        offs = (idx_b - 1) * w
        ax2.bar(
            x + offs, vals, width=w, yerr=[lo_e, hi_e], color=col, alpha=0.92,
            capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"}, label=dname,
        )
        for xi, v, he in zip(x + offs, vals, hi_e):
            ax2.text(xi, min(v + he + 2.2, 106.0), f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in matchups], fontweight="semibold", fontsize=8.8)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Defender Round Win Rate (%) · 95% Two-Axis CI")
    ax2.set_title("Learned Defender vs. Scripted Baselines (Held-Out Eval)", fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=7.8)

    fig.tight_layout(pad=1.6)
    fig_path = root / "outputs" / "phase2_league_results.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"Saved {md_path} and {fig_path}")


if __name__ == "__main__":
    main()
