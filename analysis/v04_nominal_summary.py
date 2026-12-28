"""pi0.5 nominal check (docs/plan-v0.4.md, step 1): success without backlash on LIBERO-10.

  python analysis/v04_nominal_summary.py data/v04_pi05_nominal > results/v04_pi05_nominal/summary.md
"""
import glob
import os
import sys

import pandas as pd

LIMIT, MEAN_MIN, TASK_MIN = 530, 0.87, 0.70
USED = ("KITCHEN_SCENE3_turn", "KITCHEN_SCENE4_put", "LIVING_ROOM_SCENE2_put_both_the_alphabet")


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "task?.csv"))):
        with open(f[:-4] + "_run.txt") as fh:
            task = dict(x.split("=", 1) for x in fh.read().split() if "=" in x)["task"]
        d = pd.read_csv(f)
        ok = d["true_success"].astype(bool)
        rows.append((task, len(d), (ok & (d["n_steps"] <= LIMIT)).mean(), ok.mean(), d.loc[ok, "n_steps"].median()))
    if len(rows) != 10:
        sys.exit(f"expected 10 tasks, found {len(rows)}")
    print("# pi0.5 nominal check (no backlash)\n")
    print(f"| Task | n | Success within {LIMIT} steps | Within 720 | Median steps, successes |\n|---|---|---|---|---|")
    for t, n, s, s7, m in rows:
        print(f"| {t} | {n} | {s:.2f} | {s7:.2f} | {m:.0f} |")
    mean = sum(r[2] for r in rows) / 10
    low = min(r[2] for r in rows if r[0].startswith(USED))
    print(f"| **mean** | {sum(r[1] for r in rows)} | **{mean:.3f}** | {sum(r[3] for r in rows) / 10:.3f} | |\n")
    ok = mean >= MEAN_MIN and low >= TASK_MIN
    print(f"Rule (mean >= {MEAN_MIN}, each v0.3 task >= {TASK_MIN}): mean {mean:.3f}, lowest v0.3 task {low:.2f} "
          f"-> **{'GO ON' if ok else 'STOP'}**")


if __name__ == "__main__":
    main()
