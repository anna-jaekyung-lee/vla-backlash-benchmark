"""Success rate per backlash level, nominal success, and a test of whether success depends on
the backlash magnitude once b > 0 (paper Table 1, Fig. 2, Sec. 5.2).

For each file: success by level; among degraded episodes (b > 0), a chi-square test of
success x level and a logistic regression of success on log(b).
Usage:  python sweep_summary.py <csv> <label> [<csv> <label> ...]
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency

args = sys.argv[1:]
for path, label in zip(args[0::2], args[1::2]):
    df = pd.read_csv(path)
    df["y"] = df["true_success"].astype(int)
    by = df.groupby("backlash_rad")["y"].agg(["mean", "size"])
    print(f"\n== {label}  ({path.split('/')[-1]})")
    print("  success by b: " + "  ".join(f"{b:g}:{m:.3f}(n={int(n)})" for b, (m, n) in by.iterrows()))
    dg = df[df["backlash_rad"] > 0].copy()
    _, p_chi, _, _ = chi2_contingency(pd.crosstab(dg["backlash_rad"], dg["y"]))
    dg["lb"] = np.log(dg["backlash_rad"])
    fit = smf.logit("y ~ lb", dg).fit(disp=0)
    print(f"  nominal success: {df.loc[df.backlash_rad == 0, 'y'].mean():.3f}")
    print(f"  degraded (b>0): plateau mean {dg['y'].mean():.3f} over {dg['backlash_rad'].nunique()} levels, n={len(dg)}")
    print(f"  dependence on b within degraded: chi2 p={p_chi:.3f}; logistic slope on log(b) {fit.params['lb']:+.3f} (p={fit.pvalues['lb']:.3f})")
