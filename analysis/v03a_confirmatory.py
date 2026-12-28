"""Run the pre-registered v0.3a analysis (docs/preregistration-v0.3a.md) on replicate R4.

  python analysis/v03a_confirmatory.py <root> [--models models] [--out results/v03a_R4]

<root> holds v02_R4_{scene3,scene4,livingroom2}/ as written by the collection script: b<value>.csv,
and for each job b<value>_code.sha256 and b<value>_run.txt. For each task it
  1. checks that every job ran the v0.2 simulation code (hashes in data/v02/code_sha256.txt),
     with base seed 202612234 and a recorded freeze commit;
  2. builds the K = 200 analysis file with v02_prepare.py (b = 0 excluded);
  3. scores every episode with the frozen models in models/v03_monitor_<task>.json;
  4. primary: flags the 20% of episodes with the highest risk under a monitor and under the
     imposed backlash (M_B), and compares the share of failures each catches (recall);
     95% CI from a paired episode-level bootstrap (1000 resamples, seed 0). Two monitors, each
     with its own claim and the same decision rule:
       H1  M_GS (motion + transmission statistics; needs motor- and link-side encoders)
       H2  M_G  (motion statistics only; what any robot logs), added 2026-12-28 before R4
Each is supported for a task if the CI's lower bound is above 0, and overall if that holds in at
least 2 of 3 tasks. Secondary results (no decision rule) are written to the same summary.
"""
import argparse
import glob
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from v03_monitor_lib import WINDOW, failure_risk, load_monitor_json, recall_and_selective_success  # noqa: E402

TASKS = ["scene3", "scene4", "livingroom2"]
REP, SEED = "R4", 202612234
Q, QS_SECONDARY = 0.2, (0.1, 0.3)
N_BOOT, BOOT_SEED = 1000, 0
HYPOTHESES = [("H1", "M_GS"), ("H2", "M_G")]
CLAIM = {"H1": "motion + transmission statistics (M_GS) vs imposed backlash",
         "H2": "motion statistics only, what any robot logs (M_G), vs imposed backlash"}


def expected_code_hashes():
    with open(os.path.join(ROOT, "data", "v02", "code_sha256.txt")) as f:
        return {line.split()[0] for line in f if line.strip()}


def check_jobs(directory, expected):
    csvs = sorted(f for f in glob.glob(os.path.join(directory, "b*.csv")) if not f.endswith("_selfcheck.csv"))
    problems = []
    for c in csvs:
        stem = c[:-4]
        try:
            hashes = {line.split()[0] for line in open(stem + "_code.sha256") if line.strip()}
        except FileNotFoundError:
            problems.append(f"{os.path.basename(stem)}: no _code.sha256")
            continue
        if hashes != expected:
            problems.append(f"{os.path.basename(stem)}: code hashes differ from v0.2")
        try:
            kv = dict(x.split("=", 1) for x in open(stem + "_run.txt").read().split() if "=" in x)
        except FileNotFoundError:
            problems.append(f"{os.path.basename(stem)}: no _run.txt")
            continue
        if kv.get("rep") != REP or kv.get("seed") != str(SEED):
            problems.append(f"{os.path.basename(stem)}: rep/seed {kv.get('rep')}/{kv.get('seed')}")
        if not re.fullmatch(r"[0-9a-f]{40}", kv.get("freeze", "")):
            problems.append(f"{os.path.basename(stem)}: no freeze commit recorded")
    if problems:
        sys.exit(f"{directory}:\n  " + "\n  ".join(problems))
    return len(csvs), {kv_freeze(c) for c in csvs}


def kv_freeze(csv_path):
    kv = dict(x.split("=", 1) for x in open(csv_path[:-4] + "_run.txt").read().split() if "=" in x)
    return kv["freeze"]


def within_level_auroc(risk, fails, b):
    tot = w = 0
    for lv in np.unique(b):
        m = b == lv
        if 0 < fails[m].sum() < m.sum():
            tot += roc_auc_score(fails[m], risk[m]) * m.sum()
            w += m.sum()
    return tot / w


def boot_diff(risk_a, risk_b, success, q, rng):
    n, out = len(success), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if success[i].min() == 1:
            continue
        out.append(recall_and_selective_success(risk_a[i], success[i], q)[0]
                   - recall_and_selective_success(risk_b[i], success[i], q)[0])
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--out", default=os.path.join("results", "v03a_R4"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    expected = expected_code_hashes()

    prim, sec, other, integrity = [], [], [], []
    for task in TASKS:
        src = os.path.join(a.root, f"v02_{REP}_{task}")
        n_files, freezes = check_jobs(src, expected)
        integrity.append(f"- {task}: {n_files} files, v0.2 code hashes, seed {SEED}, freeze commit(s) "
                         + ", ".join(sorted(f[:7] for f in freezes)))
        dst = os.path.join(a.out, f"{REP}_{task}_w{WINDOW}.csv")
        r = subprocess.run([sys.executable, os.path.join(HERE, "v02_prepare.py"), src, dst, "--window", str(WINDOW)],
                           capture_output=True, text=True)
        with open(dst[:-4] + ".log", "w") as f:
            f.write(r.stdout + r.stderr)
        if r.returncode != 0:
            sys.exit(r.stdout + r.stderr)

        spec = load_monitor_json(os.path.join(a.models, f"v03_monitor_{task}.json"))
        d = pd.read_csv(dst)
        success = d["true_success"].astype(int).to_numpy()
        fails = 1 - success
        b = d["backlash_rad"].to_numpy()
        risk = {m: failure_risk(spec["models"][m], d) for m in ("M_GS", "M_G", "M_B", "M_all", "M_D")}
        rec_b, sel_b = recall_and_selective_success(risk["M_B"], success, Q)
        for h, m in HYPOTHESES:
            rec_m, sel_m = recall_and_selective_success(risk[m], success, Q)
            lo, hi = boot_diff(risk[m], risk["M_B"], success, Q, np.random.default_rng(BOOT_SEED))
            prim.append(dict(h=h, m=m, task=task, n=len(d), succ=success.mean(), rec_m=rec_m, rec_b=rec_b,
                             diff=rec_m - rec_b, lo=lo, hi=hi, supported=lo > 0, sel_m=sel_m, sel_b=sel_b))
            row = dict(h=h, m=m, task=task)
            for q in QS_SECONDARY:
                rm = recall_and_selective_success(risk[m], success, q)[0]
                rb = recall_and_selective_success(risk["M_B"], success, q)[0]
                l2, h2 = boot_diff(risk[m], risk["M_B"], success, q, np.random.default_rng(BOOT_SEED))
                row[f"q{q}"] = (rm - rb, l2, h2)
            row["within"] = within_level_auroc(risk[m], fails, b)
            flagged = risk[m] >= spec["online"]["risk_threshold_by_model"][m]
            row["thr_rate"] = flagged.mean()
            row["thr_recall"] = (flagged & (fails == 1)).sum() / fails.sum()
            row["sel"] = (sel_m, sel_b)
            sec.append(row)
        other.append(dict(task=task, auroc={k: roc_auc_score(fails, v) for k, v in risk.items()},
                          rec={k: recall_and_selective_success(risk[k], success, Q)[0] for k in ("M_all", "M_D")}))

    L = [f"# v0.3a: early-failure monitor on {REP}", "", "## Integrity", ""] + integrity
    for h, m in HYPOTHESES:
        rows = [p for p in prim if p["h"] == h]
        n_sup = sum(p["supported"] for p in rows)
        L += ["", f"## Primary {h}: {CLAIM[h]}", "",
              f"Share of failures caught when flagging {Q:.0%} of episodes at step {WINDOW}.", "",
              f"| Task | Episodes | Success | Monitor ({m}) | Imposed backlash (M_B) | Difference | 95% CI | CI low > 0 |",
              "|---|---|---|---|---|---|---|---|"]
        for p in rows:
            L.append(f"| {p['task']} | {p['n']} | {p['succ']:.2f} | {p['rec_m']:.3f} | {p['rec_b']:.3f} | "
                     f"{p['diff']:+.3f} | [{p['lo']:+.3f}, {p['hi']:+.3f}] | {'yes' if p['supported'] else 'no'} |")
        L += ["", f"Decision rule (CI low > 0 in at least 2 of 3 tasks): {n_sup} of 3 -> "
              f"**{'SUPPORTED' if n_sup >= 2 else 'NOT SUPPORTED'}**"]
    L += ["", f"Random flagging catches {Q:.2f} in expectation. Ties under M_B (one risk per level) are "
          "split in equal part.", "", "## Secondary (no decision rule)", "",
          "| Monitor | Task | Δ vs M_B at 10% | Δ vs M_B at 30% | Within-level AUROC | "
          "Frozen threshold: flag rate, recall | Success unflagged: monitor / M_B |",
          "|---|---|---|---|---|---|---|"]
    for s in sec:
        q1, q3 = s["q0.1"], s["q0.3"]
        L.append(f"| {s['m']} | {s['task']} | {q1[0]:+.3f} [{q1[1]:+.3f}, {q1[2]:+.3f}] | "
                 f"{q3[0]:+.3f} [{q3[1]:+.3f}, {q3[2]:+.3f}] | {s['within']:.3f} | "
                 f"{s['thr_rate']:.2f}, {s['thr_recall']:.3f} | {s['sel'][0]:.3f} / {s['sel'][1]:.3f} |")
    L += ["", "| Task | AUROC M_GS / M_G / M_B / M_all / M_D | Recall at 20%: M_all / M_D (displacement only) |",
          "|---|---|---|"]
    for o in other:
        a_ = o["auroc"]
        L.append(f"| {o['task']} | {a_['M_GS']:.3f} / {a_['M_G']:.3f} / {a_['M_B']:.3f} / {a_['M_all']:.3f} / "
                 f"{a_['M_D']:.3f} | {o['rec']['M_all']:.3f} / {o['rec']['M_D']:.3f} |")
    text = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
