"""Exploratory summary of the pi0.5 compensation pilot (docs/plan-v0.4.md, step 2).

  python analysis/v04_pilot_summary.py data/v04_pi05_pilot > results/v04_pi05_pilot/summary.md

Same tables as v03c_pilot_summary.py, from v04_pilot_<task>_<mode>/b<value>.csv.
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v02_prepare import load_checked  # noqa: E402
from v03c_pilot_summary import MODES, POOL_FROM, diff_ci, row  # noqa: E402


def main():
    frames = []
    for directory in sorted(glob.glob(os.path.join(sys.argv[1], "v04_pilot_*"))):
        name = os.path.basename(directory)[len("v04_pilot_"):]
        mode = next(m for m in MODES if name.endswith("_" + m))
        for f in sorted(glob.glob(os.path.join(directory, "b*.csv"))):
            if f.endswith("_selfcheck.csv"):
                continue
            d = load_checked(f)
            if set(d["compensation"].astype(str)) != {mode} or set(d["policy"].astype(str)) != {"pi05_libero"}:
                sys.exit(f"{f}: compensation or policy column does not match the directory")
            frames.append(d.assign(task=name[: -len(mode) - 1], mode=mode))
    d = pd.concat(frames, ignore_index=True)
    d["true_success"] = d["true_success"].astype(bool)
    print("# pi0.5 compensation pilot (exploratory)\n")
    for task, g in d.groupby("task"):
        print(f"## {task}\n\n| b | Success, off (n) | Success, compensated (n) | Difference [95% CI] | "
              "Median steps, successes (off / on) | Displacement, first 200 steps (off / on) | Compensator on |\n"
              "|---|---|---|---|---|---|---|")
        for b, gb in g.groupby("backlash_rad"):
            print(row(f"{b:g}", gb))
        print(row(f"pooled b >= {POOL_FROM:g}", g[g["backlash_rad"] >= POOL_FROM - 1e-12]) + "\n")
    low, high = d["backlash_rad"] < 1e-3, d["backlash_rad"] >= POOL_FROM - 1e-12
    off, on = d["mode"] == "none", d["mode"] == "gap_pd"

    def diff(x, y):
        x, y = d.loc[x, "true_success"], d.loc[y, "true_success"]
        return diff_ci(int(x.sum()), len(x), int(y.sum()), len(y))

    print("## Rules (docs/plan-v0.4.md)\n\n| Task | Loss: off, b >= 0.2 minus b = 1e-4 | "
          "Gain: compensated minus off, b >= 0.2 |\n|---|---|---|")
    n_loss = n_gain = 0
    for task in sorted(d["task"].unique()):
        t = d["task"] == task
        loss, gain = diff(t & off & high, t & off & low), diff(t & on & high, t & off & high)
        n_loss += loss[2] < 0
        n_gain += gain[1] > 0
        print(f"| {task} | {loss[0]:+.3f} [{loss[1]:+.3f}, {loss[2]:+.3f}] | {gain[0]:+.3f} [{gain[1]:+.3f}, {gain[2]:+.3f}] |")
    cost = diff(on & low, off & low)
    print(f"\nAt b = 1e-4, tasks pooled: {cost[0]:+.3f} [{cost[1]:+.3f}, {cost[2]:+.3f}]\n")
    if n_loss < 2:
        verdict = "ROBUST: too little loss to recover"
    else:
        verdict = "GO ON" if n_gain >= 2 and not cost[2] < 0 else "STOP"
    print(f"Significant loss in {n_loss} tasks, significant gain in {n_gain} -> **{verdict}**")


if __name__ == "__main__":
    main()
