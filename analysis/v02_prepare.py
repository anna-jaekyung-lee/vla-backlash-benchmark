"""Prepare v0.2 collections for the frozen analysis scripts (docs/preregistration-v0.2.md).

One call handles one task x one replicate: a directory of per-condition CSVs written by the
collection job (b<value>.csv; *_selfcheck.csv files are ignored).

  1. Integrity: one header per file; true_success parses as bool; every row has
     adapter_time_per_step = 0.05 s (+-1e-6) and adapter_calls_per_step = 25; backlash_rad
     matches the file name. Any failure stops the script; nothing is silently dropped.
  2. Conditions listed in --exclude-b (default: 0, the model-bypassed baseline) are removed.
  3. With --window K, only episodes still running at step K are kept (n_steps > K), so the
     first-K-step window cannot encode how the episode ended. Excluded counts are printed.
  4. The physics-step transmission statistics replace the policy-step ones under the column
     names the frozen scripts read (reversal_rate, contact_ratio, reversal_count and their
     prefix{50,100,200}_ versions). The policy-step originals are kept as *_policystep.

Usage:
  python analysis/v02_prepare.py <dir_with_b_csvs> <out.csv> [--window 200] [--exclude-b 0]
Then, e.g.:
  python analysis/held_out_model_ladder.py R1_scene3_w200.csv R3_scene3_w200.csv SCENE3
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

PHYS = ["reversal_rate", "contact_ratio", "reversal_count"]
PREFIXES = ["", "prefix50_", "prefix100_", "prefix200_"]


def load_checked(path):
    with open(path) as f:
        n_headers = sum(1 for line in f if line.startswith("backlash_rad,"))
    if n_headers != 1:
        sys.exit(f"{path}: {n_headers} header lines (expected 1)")
    d = pd.read_csv(path)
    if d["true_success"].dtype != bool:
        sys.exit(f"{path}: true_success is {d['true_success'].dtype}, not bool")
    if not np.allclose(d["adapter_time_per_step"], 0.05, atol=1e-6):
        sys.exit(f"{path}: adapter_time_per_step != 0.05 in some rows")
    if not np.allclose(d["adapter_calls_per_step"], 25):
        sys.exit(f"{path}: adapter_calls_per_step != 25 in some rows")
    m = re.fullmatch(r"b(.+)\.csv", os.path.basename(path))
    b_file = float(m.group(1))
    if not np.allclose(d["backlash_rad"], b_file, rtol=0, atol=1e-12):
        sys.exit(f"{path}: backlash_rad does not match file name ({b_file})")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir")
    ap.add_argument("out")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--exclude-b", type=float, nargs="*", default=[0.0])
    a = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(a.indir, "b*.csv")) if not f.endswith("_selfcheck.csv"))
    if not files:
        sys.exit(f"no b*.csv in {a.indir}")
    d = pd.concat([load_checked(f) for f in files], ignore_index=True)
    print(f"{a.indir}: {len(files)} files, {len(d)} episodes")

    for b in a.exclude_b:
        n = int(np.isclose(d["backlash_rad"], b, rtol=0, atol=1e-12).sum())
        d = d[~np.isclose(d["backlash_rad"], b, rtol=0, atol=1e-12)]
        print(f"  excluded b = {b:g}: {n} episodes")

    if a.window is not None:
        early = d["n_steps"] <= a.window
        tab = d.assign(early=early).groupby("backlash_rad")["early"].agg(["sum", "size"])
        for b, row in tab.iterrows():
            print(f"  b = {b:<6g} ended at or before step {a.window}: {int(row['sum'])} of {int(row['size'])}"
                  f" (failures among them: {int((~d.loc[early & (d['backlash_rad'] == b), 'true_success']).sum())})")
        d = d[~early]

    for p in PREFIXES:
        for v in PHYS:
            src, dst = f"{p}{v}_phys", f"{p}{v}"
            if src not in d.columns:
                sys.exit(f"missing column {src}: not a v0.1.2+ log")
            d[f"{dst}_policystep"] = d[dst]
            d[dst] = d[src]

    d.to_csv(a.out, index=False)
    succ = d.groupby("backlash_rad")["true_success"].agg(["mean", "size"])
    print(f"  wrote {a.out}: {len(d)} episodes")
    for b, row in succ.iterrows():
        print(f"    b = {b:<6g} n = {int(row['size']):4d}  success = {row['mean']:.2f}")


if __name__ == "__main__":
    main()
