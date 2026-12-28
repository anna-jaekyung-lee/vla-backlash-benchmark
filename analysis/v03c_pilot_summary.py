"""Exploratory summary of the v0.3c compensation pilot (not pre-registered; see docs/plan-v0.3.md).

  python analysis/v03c_pilot_summary.py data/v03c_pilot > results/v03c_pilot/summary.md

<root> holds v03c_pilot_<task>_<mode>/b<value>.csv for mode `none` (the v0.2 physics through the
same code path) and `gap_pd`. For each task it reports, per backlash level and pooled over
b >= 0.2: success without and with compensation, the difference with a Newcombe 95% CI, the
median length of successful episodes, the mean motor-link displacement over the first 200 steps,
and how often the compensator was on.
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from v02_prepare import load_checked  # noqa: E402

MODES = ("none", "gap_pd")
POOL_FROM = 0.2


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def diff_ci(k1, n1, k0, n0):
    p1, p0 = k1 / n1, k0 / n0
    l1, u1 = wilson(k1, n1)
    l0, u0 = wilson(k0, n0)
    d = p1 - p0
    return d, d - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)


def load(root):
    frames = []
    for directory in sorted(glob.glob(os.path.join(root, "v03c_pilot_*"))):
        name = os.path.basename(directory)[len("v03c_pilot_"):]
        mode = next(m for m in MODES if name.endswith("_" + m))
        task = name[: -len(mode) - 1]
        for f in sorted(glob.glob(os.path.join(directory, "b*.csv"))):
            if f.endswith("_selfcheck.csv"):
                continue
            d = load_checked(f)
            logged = set(d["compensation"].astype(str))
            if logged != {mode}:
                sys.exit(f"{f}: compensation column says {logged}, directory says {mode}")
            frames.append(d.assign(task=task, mode=mode))
    return pd.concat(frames, ignore_index=True)


def row(label, g):
    off, on = g[g["mode"] == "none"], g[g["mode"] == "gap_pd"]
    k0, n0 = int(off["true_success"].sum()), len(off)
    k1, n1 = int(on["true_success"].sum()), len(on)
    e, lo, hi = diff_ci(k1, n1, k0, n0)
    med = [x.loc[x["true_success"], "n_steps"].median() for x in (off, on)]
    disp = [x["prefix200_mean_abs_relative_displacement"].mean() for x in (off, on)]
    return (f"| {label} | {k0 / n0:.2f} ({n0}) | {k1 / n1:.2f} ({n1}) | {e:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
            f"{med[0]:.0f} / {med[1]:.0f} | {disp[0]:.4f} / {disp[1]:.4f} | {on['comp_active_frac'].mean():.2f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    a = ap.parse_args()
    d = load(a.root)
    d["true_success"] = d["true_success"].astype(bool)
    lines = ["# v0.3c compensation pilot (exploratory)", ""]
    for task, g in d.groupby("task"):
        lines += [f"## {task}", "",
                  "| b | Success, off (n) | Success, compensated (n) | Difference [95% CI] | "
                  "Median steps, successes (off / on) | Displacement, first 200 steps (off / on) | "
                  "Compensator on |", "|---|---|---|---|---|---|---|"]
        for b, gb in g.groupby("backlash_rad"):
            lines.append(row(f"{b:g}", gb))
        lines.append(row(f"pooled b >= {POOL_FROM:g}", g[g["backlash_rad"] >= POOL_FROM - 1e-12]))
        lines.append("")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
