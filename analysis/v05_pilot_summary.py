"""Exploratory summary of the v0.5 sensing pilot (docs/plan-v0.5.md, step 1).

  python analysis/v05_pilot_summary.py data/v05_pilot > results/v05_pilot/summary.md

<root> holds v05_pilot_<policy>_<task>_<arm>/b<value>.csv, policy gr00t or pi05, arm none (no
compensation), exact (v0.3c compensator, exact sensing), good or poor (realistic sensing, law
`robust`). Reports success by arm and level, each arm's gain over `none` pooled over b = 0.3 and
0.5, the change at b = 1e-4 pooled over tasks, and the rule written in the plan before the pilot.
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v02_prepare import load_checked  # noqa: E402
from v03c_pilot_summary import diff_ci  # noqa: E402

ARMS = {"none": ("none", ""), "exact": ("gap_pd", ""), "good": ("gap_pd", "good"), "poor": ("gap_pd", "poor")}
HIGH = (0.3, 0.5)


def load(root):
    frames = []
    for directory in sorted(glob.glob(os.path.join(root, "v05_pilot_*"))):
        policy, rest = os.path.basename(directory)[len("v05_pilot_"):].split("_", 1)
        task, arm = rest.rsplit("_", 1)
        mode, sensing = ARMS[arm]
        for f in sorted(glob.glob(os.path.join(directory, "b*.csv"))):
            if f.endswith("_selfcheck.csv"):
                continue
            d = load_checked(f)
            logged = d["comp_sensing"].fillna("").astype(str) if "comp_sensing" in d else pd.Series([""] * len(d))
            if set(d["compensation"].astype(str)) != {mode} or set(logged) != {sensing}:
                sys.exit(f"{f}: compensation/sensing columns do not match the directory")
            frames.append(d.assign(policy=policy, task=task, arm=arm))
    d = pd.concat(frames, ignore_index=True)
    d["true_success"] = d["true_success"].astype(bool)
    return d


def diff(d, a, b):
    x, y = d.loc[a, "true_success"], d.loc[b, "true_success"]
    return diff_ci(int(x.sum()), len(x), int(y.sum()), len(y))


def main():
    d = load(sys.argv[1])
    print("# v0.5 sensing pilot (exploratory)\n")
    verdict = {}
    for policy, g in d.groupby("policy"):
        print(f"## {policy}\n\n### Success by arm\n\n| Task | b | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
        for (task, b), gb in g.groupby(["task", "backlash_rad"]):
            cells = [f"{gb.loc[gb['arm'] == a, 'true_success'].mean():.2f} ({(gb['arm'] == a).sum()})" for a in ARMS]
            print(f"| {task} | {b:g} | " + " | ".join(cells) + " |")
        print("\n### Gain over no compensation, pooled over b = 0.3, 0.5\n\n| Task | exact | good | poor | good / exact |\n|---|---|---|---|---|")
        n_kept = 0
        gh = g["backlash_rad"].round(6).isin(HIGH)
        for task in sorted(g["task"].unique()):
            t = (g["task"] == task) & gh
            r = {a: diff(g, t & (g["arm"] == a), t & (g["arm"] == "none")) for a in ("exact", "good", "poor")}
            n_kept += r["good"][1] > 0
            ratio = r["good"][0] / r["exact"][0] if r["exact"][0] > 0 else float("nan")
            print(f"| {task} | " + " | ".join(f"{r[a][0]:+.3f} [{r[a][1]:+.3f}, {r[a][2]:+.3f}]" for a in r) + f" | {ratio:.2f} |")
        gl = g["backlash_rad"] < 1e-3
        cost = {a: diff(g, gl & (g["arm"] == a), gl & (g["arm"] == "none")) for a in ("exact", "good", "poor")}
        print("\nAt b = 1e-4, tasks pooled, minus no compensation: "
              + ", ".join(f"{a} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" for a, c in cost.items()) + "\n")
        verdict[policy] = (n_kept, cost["good"][2] < 0)
    print("## Rule (docs/plan-v0.5.md)\n")
    ok = all(k >= 2 and not drop for k, drop in verdict.values())
    for policy, (k, drop) in verdict.items():
        print(f"- {policy}: `good` keeps a significant gain in {k} of 3 tasks; significant drop at b = 1e-4: {'yes' if drop else 'no'}")
    print(f"\n**{'GO ON: confirmatory run with good sensing' if ok else 'STOP: record, rethink before a confirmatory run'}**")


if __name__ == "__main__":
    main()
