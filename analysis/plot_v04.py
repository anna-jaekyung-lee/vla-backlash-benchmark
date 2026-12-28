"""Figure for the v0.4 result (README): compensation with GR00T N1.7 (R5) and pi0.5 (R6).

  python analysis/plot_v04.py [data] [docs/figures/v04_two_policies.png]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_v02 import GRID, INK, INK2, SERIES, TITLES, plt  # noqa: E402
from v02_confirmatory import TASKS, load_raw  # noqa: E402
from v03c_pilot_summary import wilson  # noqa: E402

ROWS = [("GR00T N1.7 (R5)", "v03c_R5", "v03c_R5"), ("pi0.5 (R6)", "v04_R6", "v04_R6")]
ARMS = [("gap_pd_lo", "compensated, told 0.7 b", "#8a8a8a", "v", ":", 1.2),
        ("gap_pd_hi", "compensated, told 1.3 b", "#8a8a8a", "^", "--", 1.2),
        ("none", "no compensation", SERIES[1], "o", "-", 2),
        ("gap_pd", "compensated, told the true b", SERIES[0], "o", "-", 2)]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data"
    out = sys.argv[2] if len(sys.argv) > 2 else "docs/figures/v04_two_policies.png"
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4), sharey=True, sharex=True)
    for r, (label, folder, prefix) in enumerate(ROWS):
        for c, task in enumerate(TASKS):
            ax = axes[r, c]
            for arm, name, color, marker, ls, lw in ARMS:
                g = load_raw(os.path.join(root, folder, f"{prefix}_{task}_{arm}")).groupby("backlash_rad")["true_success"]
                k, n = g.sum(), g.count()
                p = k / n
                if arm in ("none", "gap_pd"):
                    ci = [wilson(int(k[b]), int(n[b])) for b in p.index]
                    ax.vlines(p.index, [x[0] for x in ci], [x[1] for x in ci], color=color, lw=1.2, zorder=2)
                ax.plot(p.index, p.values, color=color, lw=lw, ls=ls, marker=marker, ms=5,
                        markeredgecolor="white", markeredgewidth=0.8, label=name, zorder=3)
            ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
            ax.set_xlim(-0.02, 0.52)
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{TITLES[task]}  ·  {label}", color=INK, fontsize=9.5, loc="left")
            if r == 1:
                ax.set_xlabel("backlash b (rad, total free-play width)")
        axes[r, 0].set_ylabel("success rate")
    h, lab = axes[0, 0].get_legend_handles_labels()
    order = [3, 2, 0, 1]
    fig.legend([h[i] for i in order], [lab[i] for i in order], frameon=False, fontsize=8, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, 0.03))
    fig.text(0.01, 0.008, "Leftmost point: b = 1e-4 (about 400 episodes); others about 200. Bars: 95% Wilson "
             "intervals. Same compensator and gains for both policies.", color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
