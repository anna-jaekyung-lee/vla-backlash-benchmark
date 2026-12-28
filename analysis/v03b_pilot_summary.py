"""Exploratory summary of the v0.3b intervention pilot (not pre-registered; see docs/plan-v0.3.md).

  python analysis/v03b_pilot_summary.py <root> [--models models]

<root> holds one directory per task and intervention, v03b_pilot_<task>_<intervention>/, each with
b<value>.csv files written by MonitoredTransmissionEnvWrapper. For each directory it
  - runs v02_prepare.py's integrity checks on every file;
  - re-scores every decided episode offline from its logged prefix-200 columns with the frozen
    monitor and checks that this equals the risk computed online (self-check);
  - reports success by monitor flag x randomized treatment, and the treatment effect
    (treated - untreated) among flagged and among unflagged episodes, with Newcombe 95% CIs;
  - reports the success of three policies estimated from the randomized cells: intervene on
    flagged episodes only, never intervene, and intervene at random at the monitor's flag rate;
  - per arm (treated / untreated): success, the share of failures that ran to the step limit,
    and the median length of successful episodes.

  python analysis/v03b_pilot_summary.py data/v03b_pilot > results/v03b_pilot/summary.md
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
from v03_monitor_lib import failure_risk, load_monitor_json  # noqa: E402

PHYS = ["reversal_rate", "contact_ratio"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def diff_ci(k1, n1, k0, n0):
    """p1 - p0 with Newcombe's hybrid score 95% CI."""
    if min(n1, n0) == 0:
        return float("nan"), float("nan"), float("nan")
    p1, p0 = k1 / n1, k0 / n0
    l1, u1 = wilson(k1, n1)
    l0, u0 = wilson(k0, n0)
    d = p1 - p0
    return d, d - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)


def as_bool(s):
    return s.astype(str).str.strip().str.lower().map({"true": True, "false": False})


def summarize(d, label):
    dec = d[as_bool(d["monitor_decided"]) == True].copy()  # noqa: E712
    flag, treat, y = as_bool(dec["monitor_flag"]), as_bool(dec["treated"]), dec["true_success"].astype(int)
    out = [f"### {label}", "",
           f"{len(d)} episodes, {len(dec)} reached the decision step; flagged {flag.mean():.2f}, "
           f"treated {treat.mean():.2f}", "",
           "| | treated: success (n) | untreated: success (n) | effect [95% CI] |", "|---|---|---|---|"]
    cells = {}
    for name, f in (("flagged", True), ("unflagged", False)):
        k1, n1 = int(y[(flag == f) & treat].sum()), int(((flag == f) & treat).sum())
        k0, n0 = int(y[(flag == f) & ~treat].sum()), int(((flag == f) & ~treat).sum())
        cells[f] = (k1, n1, k0, n0)
        e, lo, hi = diff_ci(k1, n1, k0, n0)
        out.append(f"| {name} | {k1 / max(n1, 1):.2f} ({n1}) | {k0 / max(n0, 1):.2f} ({n0}) | {e:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    pf = flag.mean()
    s = {f: (c[0] / max(c[1], 1), c[2] / max(c[3], 1)) for f, c in cells.items()}   # (treated, untreated)
    guided = pf * s[True][0] + (1 - pf) * s[False][1]
    never = pf * s[True][1] + (1 - pf) * s[False][1]
    p_t = y[treat].mean() if treat.any() else float("nan")
    p_u = y[~treat].mean() if (~treat).any() else float("nan")
    random_q = pf * p_t + (1 - pf) * p_u
    out += ["", f"Estimated success among decided episodes: flagged only {guided:.3f}, never {never:.3f}, "
            f"random at the same rate {random_q:.3f}", ""]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--models", default=os.path.join(os.path.dirname(HERE), "models"))
    ap.add_argument("--max-steps", type=int, default=720)
    a = ap.parse_args()
    arms = []
    lines = ["# v0.3b pilot (exploratory)", ""]
    for directory in sorted(glob.glob(os.path.join(a.root, "v03b_pilot_*"))):
        name = os.path.basename(directory)[len("v03b_pilot_"):]
        task, intervention = name.rsplit("_", 1)
        spec = load_monitor_json(os.path.join(a.models, f"v03_monitor_{task}.json"))
        files = sorted(f for f in glob.glob(os.path.join(directory, "b*.csv")) if not f.endswith("_selfcheck.csv"))
        d = pd.concat([load_checked(f) for f in files], ignore_index=True)

        dec = d[as_bool(d["monitor_decided"]) == True].copy()  # noqa: E712
        for v in PHYS:
            dec[f"prefix200_{v}"] = dec[f"prefix200_{v}_phys"]
        models = set(dec["monitor_model"].astype(str)) if len(dec) else {"M_G"}
        if len(models) != 1:
            sys.exit(f"{directory}: more than one monitor model in one directory: {models}")
        model = models.pop()
        offline = failure_risk(spec["models"][model], dec)
        gap = float(np.max(np.abs(offline - dec["monitor_risk"].astype(float)))) if len(dec) else 0.0
        if gap > 1e-9:
            sys.exit(f"{directory}: online and offline risk differ by up to {gap:.2e}")
        params = sorted(set(d["intervention_param"].astype(str)))
        lines += [f"## {task}, {intervention} (param {', '.join(params)}), monitor {model}; "
                  f"online = offline risk (max gap {gap:.1e})", ""]
        lines += summarize(d, "all levels")
        for b, g in d.groupby("backlash_rad"):
            lines += summarize(g, f"b = {b:g}")
        treat = as_bool(dec["treated"])
        for arm, g in (("treated", dec[treat]), ("untreated", dec[~treat])):
            ok = g["true_success"].astype(bool)
            arms.append(f"| {task} | {intervention} | {arm} | {len(g)} | {ok.mean():.2f} | "
                        f"{(g.loc[~ok, 'n_steps'] >= a.max_steps).mean():.2f} | {g.loc[ok, 'n_steps'].median():.0f} |")
    lines += ["## Per arm (decided episodes)", "",
              f"| Task | Intervention | Arm | n | Success | Failures at the {a.max_steps}-step limit | "
              "Median steps, successes |", "|---|---|---|---|---|---|---|"] + arms
    print("\n".join(lines))


if __name__ == "__main__":
    main()
