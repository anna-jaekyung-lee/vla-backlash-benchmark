"""Run the pre-registered v0.2 analysis end to end (docs/preregistration-v0.2.md).

Frozen before R3 was collected (docs/v02-validation-and-freeze.md). For each task it
  1. builds the analysis files with v02_prepare.py: K = 200 risk set and full episodes,
     b = 0 excluded, for the fit replicate and the test replicate;
  2. runs held_out_model_ladder.py (fit on the fit replicate, evaluate on the test one);
  3. reads the primary statistic: the "M_all - M_B" line of the [prefix-200] block from the
     K = 200 files (95% CI from the script's paired bootstrap, 1000 resamples, seed 0);
  4. applies the decision rule: supported for a task if the CI's lower bound is above 0,
     supported overall if that holds in at least 2 of the 3 tasks.
It also reports the pre-registered secondary results (no decision rule): M_S - M_B,
M_all - M_BG and M_all - M_G at K = 200; the full-episode ladder; success by b with a
logistic regression on log10 b over the ladder conditions; and b = 0 against b = 1e-4.

Usage:
  python analysis/v02_confirmatory.py <root> [--fit R1] [--test R3] [--out results/v02_R3]
<root> holds the collection directories v02_<REP>_{scene3,scene4,livingroom2}/.
"""
import argparse
import math
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["scene3", "scene4", "livingroom2"]
WINDOW = 200
PRIMARY = "M_all - M_B"
SECONDARY_K200 = ["M_S - M_B", "M_all - M_BG", "M_all - M_G"]

BLOCK_RE = re.compile(r"\[(full-episode|prefix-\d+)\]: Held-out model ladder")
DIFF_RE = re.compile(
    r"^\s*(M_\w+ - M_\w+)\s+\(.*?mean_diff=([+-]?[\d.]+), 95% CI=\[([+-]?[\d.]+), ([+-]?[\d.]+)\]"
)
AUROC_RE = re.compile(r"^\s*\[(M_\w+) .*?\]\s+AUROC=([\d.]+)")


def run(cmd, log_path):
    with open(log_path, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}\n  see {log_path}")


def parse_ladder(path):
    """{block: {"diff": {pair: (mean, lo, hi)}, "auroc": {model: value}}}"""
    out, block = {}, None
    for line in open(path, encoding="utf-8"):
        m = BLOCK_RE.search(line)
        if m:
            block = m.group(1)
            out[block] = {"diff": {}, "auroc": {}}
            continue
        if block is None:
            continue
        m = DIFF_RE.match(line)
        if m:
            out[block]["diff"][m.group(1)] = tuple(float(x) for x in m.group(2, 3, 4))
            continue
        m = AUROC_RE.match(line)
        if m:
            out[block]["auroc"][m.group(1)] = float(m.group(2))
    return out


def logistic_slope(x, y, iters=50):
    """Unpenalized logistic regression y ~ a + b*x by Newton-Raphson. Returns (b, se_b)."""
    X = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    cov = np.linalg.inv(H)
    return beta[1], math.sqrt(cov[1, 1])


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe_diff(k1, n1, k2, n2):
    """Rate difference p1 - p2 with Newcombe's hybrid score 95% CI."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def load_raw(directory):
    frames = []
    for name in sorted(os.listdir(directory)):
        if re.fullmatch(r"b[0-9eE.+-]+\.csv", name):
            frames.append(pd.read_csv(os.path.join(directory, name)))
    df = pd.concat(frames, ignore_index=True)
    df["true_success"] = df["true_success"].astype(str).str.strip().str.lower().map(
        {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--fit", default="R1")
    ap.add_argument("--test", default="R3")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join("results", f"v02_{a.test}")
    os.makedirs(out, exist_ok=True)
    py = sys.executable

    rows, report = [], []
    for task in TASKS:
        files = {}
        for rep in (a.fit, a.test):
            src = os.path.join(a.root, f"v02_{rep}_{task}")
            if not os.path.isdir(src):
                sys.exit(f"missing collection directory: {src}")
            for kind, extra in (("w200", ["--window", str(WINDOW)]), ("full", [])):
                dst = os.path.join(out, f"{rep}_{task}_{kind}.csv")
                run([py, os.path.join(HERE, "v02_prepare.py"), src, dst] + extra, dst[:-4] + ".log")
                files[rep, kind] = dst
        res = {}
        for kind in ("w200", "full"):
            log = os.path.join(out, f"ladder_{task}_{kind}.txt")
            run([py, os.path.join(HERE, "held_out_model_ladder.py"), files[a.fit, kind],
                 files[a.test, kind], f"{a.test}_{task}_{kind}"], log)
            res[kind] = parse_ladder(log)

        k200 = res["w200"]["prefix-200"]
        mean, lo, hi = k200["diff"][PRIMARY]
        row = {"task": task, "auroc_M_B": k200["auroc"]["M_B"], "auroc_M_all": k200["auroc"]["M_all"],
               "delta": mean, "ci_low": lo, "ci_high": hi, "supported": lo > 0}
        for pair in SECONDARY_K200:
            row[pair] = k200["diff"][pair]
        row["full_episode " + PRIMARY] = res["full"]["full-episode"]["diff"][PRIMARY]
        rows.append(row)

        raw = load_raw(os.path.join(a.root, f"v02_{a.test}_{task}"))
        by_b = raw.groupby("backlash_rad")["true_success"].agg(["sum", "count"])
        lad = raw[raw.backlash_rad > 0]
        slope, se = logistic_slope(np.log10(lad.backlash_rad.to_numpy(float)),
                                   lad.true_success.to_numpy(float))
        b0, bref = by_b.loc[0.0], by_b.loc[1e-4]
        d, dlo, dhi = newcombe_diff(int(b0["sum"]), int(b0["count"]), int(bref["sum"]), int(bref["count"]))
        report.append((task, by_b, slope, se, d, dlo, dhi))

    n_sup = sum(r["supported"] for r in rows)
    lines = [f"# v0.2 analysis: fit {a.fit}, test {a.test}", "",
             "## Primary (K = 200, [prefix-200] block, M_all - M_B)", "",
             "| Task | AUROC M_B | AUROC M_all | ΔAUROC | 95% CI | CI low > 0 |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['task']} | {r['auroc_M_B']:.3f} | {r['auroc_M_all']:.3f} | {r['delta']:+.3f} | "
                     f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {'yes' if r['supported'] else 'no'} |")
    verdict = "SUPPORTED" if n_sup >= 2 else "NOT SUPPORTED"
    lines += ["", f"Decision rule (CI low > 0 in at least 2 of 3 tasks): {n_sup} of 3 -> **{verdict}**", "",
              "## Secondary (no decision rule)", "",
              "| Task | " + " | ".join(SECONDARY_K200) + " | full-episode M_all - M_B |",
              "|---|" + "---|" * (len(SECONDARY_K200) + 1)]
    for r in rows:
        cells = [f"{r[p][0]:+.3f} [{r[p][1]:+.3f}, {r[p][2]:+.3f}]"
                 for p in SECONDARY_K200 + ["full_episode " + PRIMARY]]
        lines.append(f"| {r['task']} | " + " | ".join(cells) + " |")
    lines += ["", "Full-episode features partly encode episode length, and so the outcome.", "",
              f"### Success by b ({a.test})", ""]
    for task, by_b, slope, se, d, dlo, dhi in report:
        rates = ", ".join(f"{b:g}: {int(s)}/{int(n)} ({s / n:.2f})" for b, (s, n) in by_b.iterrows())
        lines += [f"- **{task}**: {rates}",
                  f"  - logistic slope on log10 b (b > 0): {slope:+.3f} (SE {se:.3f})",
                  f"  - success at b = 0 minus b = 1e-4: {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}] (Newcombe 95% CI)"]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
