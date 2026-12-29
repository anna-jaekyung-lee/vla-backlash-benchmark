"""Exploratory summary of the v0.6 pilot: compensation with no link-side encoder (docs/plan-v0.6.md).

  python analysis/v06_pilot_summary.py data/v06_pilot > results/v06_pilot/summary.md

<root> holds v06_pilot_<policy>_<task>_<arm>/b<value>.csv, policy gr00t or pi05, arm none (no
compensation), exact (v0.3c compensator, exact sensing), motor or motor_poor (sim/compensation_motor.py,
presets good and poor). Reports success by arm and level, each arm's gain over `none` pooled over
b = 0.3 and 0.5, the change at b = 0.1 pooled over tasks, the calibrated b_hat, and the rule written
in the plan before the pilot.
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v02_prepare import load_checked  # noqa: E402
from v03c_pilot_summary import diff_ci  # noqa: E402

ARMS = {"none": ("none", ""), "exact": ("gap_pd", ""), "motor": ("gap_pd", "good"), "motor_poor": ("gap_pd", "poor")}
HIGH = (0.3, 0.5)


def load(root):
    frames = []
    for directory in sorted(glob.glob(os.path.join(root, "v06_pilot_*"))):
        policy, rest = os.path.basename(directory)[len("v06_pilot_"):].split("_", 1)
        arm = next(a for a in sorted(ARMS, key=len, reverse=True) if rest.endswith("_" + a))
        task = rest[:-len(arm) - 1]
        mode, preset = ARMS[arm]
        for f in sorted(glob.glob(os.path.join(directory, "b*.csv"))):
            if f.endswith("_selfcheck.csv"):
                continue
            d = load_checked(f)
            logged = d["comp_motor"].fillna("").astype(str) if "comp_motor" in d else pd.Series([""] * len(d))
            if set(d["compensation"].astype(str)) != {mode} or set(logged) != {preset}:
                sys.exit(f"{f}: compensation/comp_motor columns do not match the directory")
            frames.append(d.assign(policy=policy, task=task, arm=arm))
    d = pd.concat(frames, ignore_index=True)
    d["true_success"] = d["true_success"].astype(bool)
    return d


def diff(d, a, b):
    x, y = d.loc[a, "true_success"], d.loc[b, "true_success"]
    return diff_ci(int(x.sum()), len(x), int(y.sum()), len(y))


def fmt(r):
    return f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"


def main():
    d = load(sys.argv[1])
    print("# v0.6 pilot: compensation with no link-side encoder (exploratory)\n")
    for preset in ("motor", "motor_poor"):
        m = d[d["arm"] == preset]
        if len(m):
            bh = m.groupby("backlash_rad")["comp_b_hat"].agg(["min", "max"])
            print(f"Calibrated b_hat ({preset}): " + ", ".join(
                f"b = {b:g}: {r['min']:.4f}-{r['max']:.4f}" for b, r in bh.iterrows()))
    print()
    verdict = {}
    for policy, g in d.groupby("policy"):
        print(f"## {policy}\n\n### Success by arm\n\n| Task | b | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
        for (task, b), gb in g.groupby(["task", "backlash_rad"]):
            cells = [f"{gb.loc[gb['arm'] == a, 'true_success'].mean():.2f} ({(gb['arm'] == a).sum()})" for a in ARMS]
            print(f"| {task} | {b:g} | " + " | ".join(cells) + " |")
        print("\n### Gain over no compensation, pooled over b = 0.3, 0.5\n\n"
              "| Task | exact | motor | motor_poor | motor / exact |\n|---|---|---|---|---|")
        n_kept = 0
        gh = g["backlash_rad"].round(6).isin(HIGH)
        for task in sorted(g["task"].unique()):
            t = (g["task"] == task) & gh
            r = {a: diff(g, t & (g["arm"] == a), t & (g["arm"] == "none")) for a in ("exact", "motor", "motor_poor")}
            n_kept += r["motor"][1] > 0
            ratio = r["motor"][0] / r["exact"][0] if r["exact"][0] > 0 else float("nan")
            print(f"| {task} | " + " | ".join(fmt(r[a]) for a in r) + f" | {ratio:.2f} |")
        g1 = g["backlash_rad"].round(6) == 0.1
        low = {a: diff(g, g1 & (g["arm"] == a), g1 & (g["arm"] == "none")) for a in ("exact", "motor", "motor_poor")}
        print("\nAt b = 0.1, tasks pooled, minus no compensation: "
              + ", ".join(f"{a} {fmt(c)}" for a, c in low.items()) + "\n")
        verdict[policy] = (n_kept, low["motor"][2] < 0)
    print("## Rule (docs/plan-v0.6.md)\n")
    ok = len(verdict) == 2 and all(k >= 2 and not drop for k, drop in verdict.values())
    for policy, (k, drop) in verdict.items():
        print(f"- {policy}: `motor` keeps a significant gain in {k} of 3 tasks; significant drop at b = 0.1: "
              f"{'yes' if drop else 'no'}")
    print(f"\n**{'GO ON: pre-register a confirmatory run with motor-only compensation' if ok else 'STOP: record, rethink before a confirmatory run'}**")


if __name__ == "__main__":
    main()
