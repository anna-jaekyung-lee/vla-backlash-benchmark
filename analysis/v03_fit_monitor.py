"""Fit and freeze the v0.3 early-failure monitor, one per task, on all v0.2 data (R1-R3).

  python analysis/v03_fit_monitor.py [data/v02] [models]

For each task: builds the K = 200 analysis files with v02_prepare.py (b = 0 excluded, episodes
still running at step 200), pools R1-R3, and fits (held_out_model_ladder.py specs):
  M_GS   generic motion + transmission statistics of the first 200 steps, no backlash level
  M_G    generic motion statistics only: what any robot logs (added 2026-12-28, before R4)
  M_B    imposed backlash only (level dummies)                       (comparator)
  M_all  M_GS + backlash                                             (secondary)
  M_D    mean motor-link displacement only                           (secondary; a proxy for b)
M_GS's transmission statistics include the motor-link displacement, which needs encoders on both
sides of the gear on a real robot and tracks b almost exactly. The online risk thresholds are the
80th percentile of each candidate monitor's fitted risk on the fitting data, so that about 20% of
episodes are flagged. Writes models/v03_monitor_<task>.json.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from v03_monitor_lib import DISPLACEMENT, FEATURES, GENERIC_FEATURES, WINDOW, failure_risk, fit_logit  # noqa: E402

TASKS = ["scene3", "scene4", "livingroom2"]
REPS = ["R1", "R2", "R3"]
FLAG_RATE = 0.2


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data/v02"
    out = sys.argv[2] if len(sys.argv) > 2 else "models"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(root, "collection_log.csv")) as f:
        task_strings = {r["file"].split("/")[0].split("_", 2)[2]: r["task"] for r in csv.DictReader(f)}

    with tempfile.TemporaryDirectory() as tmp:
        for task in TASKS:
            frames, hashes = [], {}
            for rep in REPS:
                src = os.path.join(root, f"v02_{rep}_{task}")
                dst = os.path.join(tmp, f"{rep}_{task}.csv")
                r = subprocess.run([sys.executable, os.path.join(HERE, "v02_prepare.py"), src, dst,
                                    "--window", str(WINDOW)], capture_output=True, text=True)
                if r.returncode != 0:
                    sys.exit(r.stdout + r.stderr)
                frames.append(pd.read_csv(dst).assign(replicate=rep))
                for name in sorted(os.listdir(src)):
                    if name.endswith(".csv"):
                        hashes[f"v02_{rep}_{task}/{name}"] = sha256(os.path.join(src, name))
            d = pd.concat(frames, ignore_index=True)
            levels = sorted(d["backlash_rad"].unique())
            models = {
                "M_GS": fit_logit(d, FEATURES),
                "M_B": fit_logit(d, [], levels=levels),
                "M_all": fit_logit(d, FEATURES, levels=levels),
                "M_G": fit_logit(d, GENERIC_FEATURES),
                "M_D": fit_logit(d, [DISPLACEMENT]),
            }
            thresholds = {m: float(np.quantile(failure_risk(models[m], d), 1 - FLAG_RATE)) for m in ("M_GS", "M_G")}
            threshold = thresholds["M_GS"]
            fails = 1 - d["true_success"].astype(int)
            spec = {
                "version": "v0.3a",
                "task": task,
                "task_string": task_strings[task],
                "window": WINDOW,
                "fit_data": {"replicates": REPS, "n_episodes": int(len(d)),
                             "n_by_replicate": d["replicate"].value_counts().sort_index().to_dict(),
                             "excluded": "b = 0; episodes that ended at or before step 200",
                             "sha256": hashes},
                "models": models,
                "online": {"model": "M_GS", "flag_rate": FLAG_RATE, "risk_threshold": threshold,
                           "risk_threshold_by_model": thresholds},
                "in_sample": {m: float(roc_auc_score(fails, failure_risk(models[m], d))) for m in models},
            }
            path = os.path.join(out, f"v03_monitor_{task}.json")
            with open(path, "w") as f:
                json.dump(spec, f, indent=1)
                f.write("\n")
            print(f"{task}: n = {len(d)}, thresholds " + ", ".join(f"{m} {v:.4f}" for m, v in thresholds.items())
                  + ", in-sample AUROC "
                  + ", ".join(f"{m} {v:.3f}" for m, v in spec["in_sample"].items()) + f" -> {path}")


if __name__ == "__main__":
    main()
