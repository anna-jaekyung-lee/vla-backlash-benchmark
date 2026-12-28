"""Run the pre-registered v0.4 analysis (docs/preregistration-v0.4.md) on pi0.5 replicate R6.

  python analysis/v04_confirmatory.py <root> [--out results/v04_R6]

Same design, tests and decision rules as the v0.3c analysis of GR00T on R5
(analysis/v03c_confirmatory.py, whose functions are reused unchanged); only the policy, the
replicate, the seed and the code that ran it differ. <root> holds v04_R6_<task>_<arm>/b<value>.csv
with _code.sha256 and _run.txt for each job.
  Primary   per task, success(gap_pd) - success(none) pooled over b = 0.2, 0.3, 0.5.
            Supported if the 95% CI's lower bound is above 0 in at least 2 of 3 tasks.
  Safety    b = 1e-4, pooled over the 3 tasks: same difference. Non-inferior if the 95% CI's
            lower bound is above -0.05.
All integrity checks run before any outcome is read.
"""
import argparse
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from v02_prepare import load_checked  # noqa: E402
from v03c_confirmatory import ARMS, GAINS, HIGH, MARGIN, N_REQUESTED, TASKS, contrast, fmt, sha  # noqa: E402

REP, SEED, POLICY = "R6", 202612286, "pi05_libero"
OPENPI = "215abfb217dbac7d5f1273282331b9b1866c0479"
SIM_FILES = {"degradation_injection.py": "degradation_injection.py",
             "monitor_intervention.py": "monitor_intervention.py",
             "compensation.py": "compensation.py",
             "rollout_pi05.py": os.path.join("pi05_integration", "rollout_pi05.py")}


def expected_hashes():
    return {name: sha(os.path.join(ROOT, "sim", rel)) for name, rel in SIM_FILES.items()}


def load(root):
    expected, problems, frames, freezes = expected_hashes(), [], [], set()
    for task, task_string in TASKS.items():
        for arm, (mode, scale, levels) in ARMS.items():
            for b in levels:
                stem = os.path.join(root, f"v04_{REP}_{task}_{arm}", f"b{b}")
                name = os.path.relpath(stem, root)
                missing = [x for x in (".csv", "_code.sha256", "_run.txt") if not os.path.exists(stem + x)]
                if missing:
                    problems.append(f"{name}: missing {missing}")
                    continue
                with open(stem + "_code.sha256") as f:
                    got = {ln.split()[1]: ln.split()[0] for ln in f if ln.strip()}
                if got != expected:
                    problems.append(f"{name}: code hashes differ from the frozen ones")
                with open(stem + "_run.txt") as f:
                    kv = dict(x.split("=", 1) for x in f.read().split() if "=" in x)
                n_req = N_REQUESTED.get(b, 200)
                want = {"rep": REP, "seed": str(SEED), "arm": arm, "b": b, "task": task_string,
                        "n_episodes": str(n_req), "policy": POLICY, "openpi": OPENPI}
                bad = {k: kv.get(k) for k, v in want.items() if kv.get(k) != v}
                if bad:
                    problems.append(f"{name}: run record {bad}")
                if not re.fullmatch(r"[0-9a-f]{40}", kv.get("freeze", "")):
                    problems.append(f"{name}: no freeze commit")
                freezes.add(kv.get("freeze", ""))
                d = load_checked(stem + ".csv")
                if len(d) < n_req:
                    problems.append(f"{name}: {len(d)} episodes, {n_req} requested")
                if set(d["compensation"].astype(str)) != {mode} or set(d["policy"].astype(str)) != {POLICY}:
                    problems.append(f"{name}: compensation or policy column is wrong")
                for col, v in {**GAINS, "comp_backlash_scale": scale}.items():
                    if not (d[col].astype(float) == v).all():
                        problems.append(f"{name}: {col} is not {v}")
                frames.append(d.assign(task=task, arm=arm, level=b))
    if len(freezes) > 1:
        problems.append(f"more than one freeze commit: {sorted(freezes)}")
    if problems:
        sys.exit("integrity checks failed; no outcome was read:\n  " + "\n  ".join(problems))
    return pd.concat(frames, ignore_index=True), freezes.pop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=os.path.join("results", "v04_R6"))
    a = ap.parse_args()
    d, freeze = load(a.root)
    head = "| {} | No compensation (n) | Compensated (n) | Difference [95% CI] |"
    L = [f"# v0.4: backlash compensation with pi0.5 on {REP}", "",
         f"{len(d)} episodes, 48 files, all integrity checks passed, freeze commit {freeze[:7]}.", "",
         "## Primary: success pooled over b = 0.2, 0.3, 0.5", "", head.format("Task") + " CI low > 0 |",
         "|---|---|---|---|---|"]
    n_sup = 0
    for t in TASKS:
        r = contrast(d, "gap_pd", HIGH, t)
        n_sup += r[5] > 0
        L.append(fmt(t, r, f" {'yes' if r[5] > 0 else 'no'} |"))
    L += ["", f"Decision rule (at least 2 of 3 tasks): {n_sup} of 3 -> "
          f"**{'SUPPORTED' if n_sup >= 2 else 'NOT SUPPORTED'}**", "",
          "## Safety: b = 1e-4, three tasks pooled", "", head.format(""), "|---|---|---|---|"]
    r = contrast(d, "gap_pd", ["1e-4"])
    L += [fmt("all tasks", r), "", f"Margin -{MARGIN}: CI low {r[5]:+.3f} -> "
          f"**{'NON-INFERIOR' if r[5] > -MARGIN else 'NOT SHOWN NON-INFERIOR'}**", "",
          "## Secondary (no decision rule)", "", "### By level", "", head.format("Task, b"), "|---|---|---|---|"]
    for t in TASKS:
        for b in ARMS["gap_pd"][2]:
            L.append(fmt(f"{t}, {b}", contrast(d, "gap_pd", [b], t)))
    L += ["", "### Compensator told the wrong b (pooled over b = 0.2, 0.3, 0.5)", "",
          head.format("Task, assumed b"), "|---|---|---|---|"]
    for t in TASKS:
        for arm, label in (("gap_pd_lo", "0.7 b"), ("gap_pd", "b"), ("gap_pd_hi", "1.3 b")):
            L.append(fmt(f"{t}, {label}", contrast(d, arm, HIGH, t)))
    text = "\n".join(L) + "\n"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
