"""Figures for the v0.2 results (README).

  python analysis/plot_v02.py [data/v02] [results/v02_R3] [docs/figures]

Reads the per-condition CSVs and the ladder output written by v02_confirmatory.py, and writes
v02_success_vs_b.png (success rate by b, each replicate) and v02_ladder.png (R3 ΔAUROC at K = 200).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v02_confirmatory import TASKS, load_raw, parse_ladder  # noqa: E402

TITLES = {"scene3": "SCENE3", "scene4": "SCENE4", "livingroom2": "LIVING_ROOM2"}
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OFF_X = -0.065  # where b = 0 (model bypassed) is drawn

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def success_figure(data_root, out):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), sharey=True)
    for ax, task in zip(axes, TASKS):
        for color, rep in zip(SERIES, ["R1", "R2", "R3"]):
            raw = load_raw(os.path.join(data_root, f"v02_{rep}_{task}"))
            s = raw.groupby("backlash_rad")["true_success"].mean()
            on = s[s.index > 0]
            label = f"{rep} (confirmatory)" if rep == "R3" else rep
            ax.plot(on.index, on.values, color=color, lw=2, marker="o", ms=4.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=3)
            ax.plot([OFF_X], [s.loc[0.0]], color=color, marker="o", ms=4.5, mfc="white", mew=1.5,
                    ls="none", zorder=3)
        ax.axvline(-0.033, color=GRID, lw=1)
        ax.set_xticks([OFF_X, 0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_xticklabels(["off", "0", "0.1", "0.2", "0.3", "0.4", "0.5"])
        ax.set_xlim(-0.09, 0.52)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(TITLES[task], color=INK, fontsize=10, loc="left")
        ax.set_xlabel("backlash b (rad, total free-play width)")
    axes[0].set_ylabel("success rate")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.text(0.01, 0.005, "'off' (hollow): b = 0, transmission model bypassed. First filled point: b = 1e-4, "
             "model on with near-zero backlash. About 104 episodes per point.", color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def ladder_figure(results_dir, out):
    pairs = [("M_all - M_B", "M_all − M_B: everything vs. imposed backlash (primary)"),
             ("M_S - M_B", "M_S − M_B: transmission state alone vs. imposed backlash"),
             ("M_all - M_BG", "M_all − M_BG: transmission state beyond backlash + generic motion")]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for t_i, task in enumerate(TASKS):
        k200 = parse_ladder(os.path.join(results_dir, f"ladder_{task}_w200.txt"))["prefix-200"]["diff"]
        for p_i, ((pair, label), color) in enumerate(zip(pairs, SERIES)):
            mean, lo, hi = k200[pair]
            y = t_i + (p_i - 1) * 0.22
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=3)
            ax.plot([mean], [y], marker="o", ms=5.5, color=color, markeredgecolor="white",
                    markeredgewidth=0.8, ls="none", zorder=4, label=label if t_i == 0 else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(TASKS)))
    ax.set_yticklabels([TITLES[t] for t in TASKS])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("held-out ΔAUROC, first 200 steps (R3; 95% paired bootstrap CI)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data_root = sys.argv[1] if len(sys.argv) > 1 else "data/v02"
    results_dir = sys.argv[2] if len(sys.argv) > 2 else "results/v02_R3"
    fig_dir = sys.argv[3] if len(sys.argv) > 3 else "docs/figures"
    success_figure(data_root, os.path.join(fig_dir, "v02_success_vs_b.png"))
    ladder_figure(results_dir, os.path.join(fig_dir, "v02_ladder.png"))
    print("wrote", fig_dir)
