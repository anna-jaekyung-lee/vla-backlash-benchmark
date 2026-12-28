"""Run the pre-registered v0.3a analysis (docs/preregistration-v0.3a.md) on replicate R4.

  python analysis/v03a_confirmatory.py <root> [--models models] [--out results/v03a_R4]

<root> holds v02_R4_{scene3,scene4,livingroom2}/ as written by the collection script: b<value>.csv,
and for each job b<value>_code.sha256 and b<value>_run.txt. For each task it
  1. checks that every job ran the v0.2 simulation code (hashes in data/v02/code_sha256.txt),
     with base seed 202612234 and a recorded freeze commit;
  2. builds the K = 200 analysis file with v02_prepare.py (b = 0 excluded);
  3. scores every episode with the frozen models in models/v03_monitor_<task>.json;
  4. primary: flags the 20% of episodes with the highest risk under the monitor (M_GS) and under
     the imposed backlash (M_B), and compares the share of failures each catches (recall);
     95% CI from a paired episode-level bootstrap (1000 resamples, seed 0).
Supported for a task if the CI's lower bound is above 0; overall if that holds in at least 2 of 3.
Secondary results (no decision rule) are written to the same summary.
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

    prim, sec, integrity = [], [], []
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
        risk = {m: failure_risk(spec["models"][m], d) for m in ("M_GS", "M_B", "M_all")}

        rec_gs, sel_gs = recall_and_selective_success(risk["M_GS"], success, Q)
        rec_b, sel_b = recall_and_selective_success(risk["M_B"], success, Q)
        lo, hi = boot_diff(risk["M_GS"], risk["M_B"], success, Q, np.random.default_rng(BOOT_SEED))
        prim.append(dict(task=task, n=len(d), succ=success.mean(), rec_gs=rec_gs, rec_b=rec_b,
                         diff=rec_gs - rec_b, lo=lo, hi=hi, supported=lo > 0, sel_gs=sel_gs, sel_b=sel_b))

        row = dict(task=task)
        for q in QS_SECONDARY:
            rg = recall_and_selective_success(risk["M_GS"], success, q)[0]
            rb = recall_and_selective_success(risk["M_B"], success, q)[0]
            l2, h2 = boot_diff(risk["M_GS"], risk["M_B"], success, q, np.random.default_rng(BOOT_SEED))
            row[f"q{q}"] = (rg - rb, l2, h2)
        row["rec_all"] = recall_and_selective_success(risk["M_all"], success, Q)[0]
        row["auroc"] = {m: roc_auc_score(fails, risk[m]) for m in risk}
        row["within"] = within_level_auroc(risk["M_GS"], fails, b)
        flagged = risk["M_GS"] >= spec["online"]["risk_threshold"]
        row["thr_rate"] = flagged.mean()
        row["thr_recall"] = (flagged & (fails == 1)).sum() / fails.sum()
        sec.append(row)

    n_sup = sum(p["supported"] for p in prim)
    verdict = "SUPPORTED" if n_sup >= 2 else "NOT SUPPORTED"
    L = [f"# v0.3a: early-failure monitor on {REP}", "", "## Integrity", ""] + integrity + [
        "", f"## Primary: share of failures caught when flagging {Q:.0%} of episodes at step {WINDOW}", "",
        "| Task | Episodes | Success | Monitor (M_GS) | Imposed backlash (M_B) | Difference | 95% CI | CI low > 0 |",
        "|---|---|---|---|---|---|---|---|"]
    for p in prim:
        L.append(f"| {p['task']} | {p['n']} | {p['succ']:.2f} | {p['rec_gs']:.3f} | {p['rec_b']:.3f} | "
                 f"{p['diff']:+.3f} | [{p['lo']:+.3f}, {p['hi']:+.3f}] | {'yes' if p['supported'] else 'no'} |")
    L += ["", f"Random flagging catches {Q:.2f} in expectation. Ties under M_B (one risk per level) are "
          "split in equal part.", "",
          f"Decision rule (CI low > 0 in at least 2 of 3 tasks): {n_sup} of 3 -> **{verdict}**", "",
          "## Secondary (no decision rule)", "",
          "| Task | Δ at 10% | Δ at 30% | M_all recall at 20% | AUROC M_GS / M_B / M_all | "
          "Within-level AUROC (M_GS) | Frozen threshold: flag rate, recall | Success unflagged: M_GS / M_B |",
          "|---|---|---|---|---|---|---|---|"]
    for s, p in zip(sec, prim):
        q1, q3 = s["q0.1"], s["q0.3"]
        L.append(f"| {s['task']} | {q1[0]:+.3f} [{q1[1]:+.3f}, {q1[2]:+.3f}] | {q3[0]:+.3f} [{q3[1]:+.3f}, {q3[2]:+.3f}] | "
                 f"{s['rec_all']:.3f} | {s['auroc']['M_GS']:.3f} / {s['auroc']['M_B']:.3f} / {s['auroc']['M_all']:.3f} | "
                 f"{s['within']:.3f} | {s['thr_rate']:.2f}, {s['thr_recall']:.3f} | {p['sel_gs']:.3f} / {p['sel_b']:.3f} |")
    text = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
