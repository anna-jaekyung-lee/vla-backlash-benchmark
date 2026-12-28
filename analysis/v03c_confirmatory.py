"""Run the pre-registered v0.3c analysis (docs/preregistration-v0.3c.md) on replicate R5.

  python analysis/v03c_confirmatory.py <root> [--out results/v03c_R5]

<root> holds v03c_R5_<task>_<arm>/b<value>.csv with _code.sha256 and _run.txt for each job.
Arms: none, gap_pd, gap_pd_lo and gap_pd_hi (compensator told 0.7 b and 1.3 b).
  Primary   per task, success(gap_pd) - success(none) pooled over b = 0.2, 0.3, 0.5.
            Supported if the 95% CI's lower bound is above 0 in at least 2 of 3 tasks.
  Safety    b = 1e-4, pooled over the 3 tasks: same difference. Non-inferior if the 95% CI's
            lower bound is above -0.05.
CIs are Newcombe's hybrid score intervals. All integrity checks run before any outcome is read.
"""
import argparse
import hashlib
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from v02_prepare import load_checked  # noqa: E402
from v03c_pilot_summary import diff_ci  # noqa: E402

TASKS = {"scene3": "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
         "scene4": "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
         "livingroom2": "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket"}
REP, SEED, MARGIN = "R5", 202612283, 0.05
HIGH = ["0.2", "0.3", "0.5"]
ARMS = {"none": ("none", 1.0, ["1e-4", "0.1"] + HIGH), "gap_pd": ("gap_pd", 1.0, ["1e-4", "0.1"] + HIGH),
        "gap_pd_lo": ("gap_pd", 0.7, HIGH), "gap_pd_hi": ("gap_pd", 1.3, HIGH)}
N_REQUESTED = {"1e-4": 400}            # 200 at every other level
GAINS = {"comp_stiffness": 1e3, "comp_damping": 60.0, "comp_max_torque": 50.0}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def expected_hashes():
    e = {n: sha(os.path.join(ROOT, "sim", n))
         for n in ("degradation_injection.py", "monitor_intervention.py", "compensation.py")}
    e["gr00t/eval/rollout_policy.py"] = "10249d325218d18d13ba7591561cc0f6084f09f470669b483c9ce5d1b462ed3d"
    e["gr00t/eval/rollout_policy_v03.py"] = "98dfbd4515885158521a1cb0ba32a8a682c5eb14734241ec434b757c0c1b4e63"
    return e


def load(root):
    expected, problems, frames, freezes = expected_hashes(), [], [], set()
    for task, task_string in TASKS.items():
        for arm, (mode, scale, levels) in ARMS.items():
            for b in levels:
                stem = os.path.join(root, f"v03c_{REP}_{task}_{arm}", f"b{b}")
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
                        "n_episodes": str(n_req)}
                bad = {k: kv.get(k) for k, v in want.items() if kv.get(k) != v}
                if bad:
                    problems.append(f"{name}: run record {bad}")
                if not re.fullmatch(r"[0-9a-f]{40}", kv.get("freeze", "")):
                    problems.append(f"{name}: no freeze commit")
                freezes.add(kv.get("freeze", ""))
                d = load_checked(stem + ".csv")
                if len(d) < n_req:
                    problems.append(f"{name}: {len(d)} episodes, {n_req} requested")
                if set(d["compensation"].astype(str)) != {mode}:
                    problems.append(f"{name}: compensation column is not {mode}")
                for col, v in {**GAINS, "comp_backlash_scale": scale}.items():
                    if not (d[col].astype(float) == v).all():
                        problems.append(f"{name}: {col} is not {v}")
                frames.append(d.assign(task=task, arm=arm, level=b))
    if len(freezes) > 1:
        problems.append(f"more than one freeze commit: {sorted(freezes)}")
    if problems:
        sys.exit("integrity checks failed; no outcome was read:\n  " + "\n  ".join(problems))
    return pd.concat(frames, ignore_index=True), freezes.pop()


def contrast(d, arm, levels, task=None):
    d = d[d["level"].isin(levels)]
    if task:
        d = d[d["task"] == task]
    a, c = d.loc[d["arm"] == arm, "true_success"], d.loc[d["arm"] == "none", "true_success"]
    return (c.mean(), len(c), a.mean(), len(a)) + diff_ci(int(a.sum()), len(a), int(c.sum()), len(c))


def fmt(label, r, extra=""):
    return f"| {label} | {r[0]:.3f} ({r[1]}) | {r[2]:.3f} ({r[3]}) | {r[4]:+.3f} [{r[5]:+.3f}, {r[6]:+.3f}] |{extra}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=os.path.join("results", "v03c_R5"))
    a = ap.parse_args()
    d, freeze = load(a.root)
    head = "| {} | No compensation (n) | Compensated (n) | Difference [95% CI] |"
    L = [f"# v0.3c: backlash compensation on {REP}", "",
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
          "## Safety: b = 1e-4, three tasks pooled", "", head.format("") , "|---|---|---|---|"]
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
