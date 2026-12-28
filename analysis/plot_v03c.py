"""Figure for the v0.3c result (README): success by backlash, with and without compensation, on R5.

  python analysis/plot_v03c.py [data/v03c_R5] [docs/figures/v03c_compensation.png]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_v02 import GRID, INK, INK2, SERIES, TITLES, plt  # noqa: E402
from v02_confirmatory import TASKS, load_raw  # noqa: E402
from v03c_pilot_summary import wilson  # noqa: E402

ARMS = [("gap_pd_lo", "compensated, told 0.7 b", "#8a8a8a", "v", ":", 1.2),
        ("gap_pd_hi", "compensated, told 1.3 b", "#8a8a8a", "^", "--", 1.2),
        ("none", "no compensation", SERIES[1], "o", "-", 2),
        ("gap_pd", "compensated, told the true b", SERIES[0], "o", "-", 2)]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data/v03c_R5"
    out = sys.argv[2] if len(sys.argv) > 2 else "docs/figures/v03c_compensation.png"
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)
    for ax, task in zip(axes, TASKS):
        for arm, label, color, marker, ls, lw in ARMS:
            g = load_raw(os.path.join(root, f"v03c_R5_{task}_{arm}")).groupby("backlash_rad")["true_success"]
            k, n = g.sum(), g.count()
            p = k / n
            if arm in ("none", "gap_pd"):
                ci = [wilson(int(k[b]), int(n[b])) for b in p.index]
                ax.vlines(p.index, [c[0] for c in ci], [c[1] for c in ci], color=color, lw=1.2, zorder=2)
            ax.plot(p.index, p.values, color=color, lw=lw, ls=ls, marker=marker, ms=5,
                    markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=3)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_xlim(-0.02, 0.52)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(TITLES[task], color=INK, fontsize=10, loc="left")
        ax.set_xlabel("backlash b (rad, total free-play width)")
    axes[0].set_ylabel("success rate")
    h, lab = axes[0].get_legend_handles_labels()
    order = [3, 2, 0, 1]
    fig.legend([h[i] for i in order], [lab[i] for i in order], frameon=False, fontsize=8, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, 0.045))
    fig.text(0.01, 0.012, "Replicate R5. Leftmost point: b = 1e-4 (about 404 episodes); others about 204. "
             "Bars: 95% Wilson intervals.", color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
