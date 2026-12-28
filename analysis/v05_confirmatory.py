"""Run the pre-registered v0.5 analysis (docs/preregistration-v0.5.md): compensation with
realistic sensing, GR00T N1.7 on replicate R7 and pi0.5 on replicate R8.

  python analysis/v05_confirmatory.py <root> [--out results/v05_R7R8]

<root> holds v05_R7_<task>_<arm>/ (GR00T) and v05_R8_<task>_<arm>/ (pi0.5), each with b<value>.csv,
b<value>_code.sha256 and b<value>_run.txt. Arms: none, exact (v0.3c compensator, exact sensing),
good and poor (sim/compensation_sensing.py presets). For each policy separately:
  Primary   per task, success(good) - success(none) pooled over b = 0.3 and 0.5. Supported if the
            95% CI's lower bound is above 0 in at least 2 of 3 tasks.
  Safety    b = 1e-4, pooled over the 3 tasks: the same difference. Non-inferior if the 95% CI's
            lower bound is above -0.05.
CIs are Newcombe hybrid score intervals. All integrity checks run before any outcome is read.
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
from v03c_confirmatory import GAINS, MARGIN, TASKS, fmt, sha  # noqa: E402
from v03c_pilot_summary import diff_ci  # noqa: E402

ARMS = {"none": ("none", ""), "exact": ("gap_pd", ""), "good": ("gap_pd", "good"), "poor": ("gap_pd", "poor")}
LEVELS = ["1e-4", "0.1", "0.3", "0.5"]
HIGH = ["0.3", "0.5"]
N_REQUESTED = {"1e-4": 400}            # 200 at every other level
SIM = ["degradation_injection.py", "monitor_intervention.py", "compensation.py", "compensation_sensing.py"]
POLICIES = {
    "R7": dict(name="GR00T N1.7", seed=202612293, policy=None, extra={
        "gr00t/eval/rollout_policy.py": "10249d325218d18d13ba7591561cc0f6084f09f470669b483c9ce5d1b462ed3d",
        "gr00t/eval/rollout_policy_v05.py": "599350128c11c9edd76572ce1e9cbf34b72867242bc3495ff6d0614df7e16110"}),
    "R8": dict(name="pi0.5", seed=202612294, policy="pi05_libero", extra={
        "rollout_pi05.py": os.path.join("pi05_integration", "rollout_pi05.py"),
        "rollout_pi05_v05.py": os.path.join("pi05_integration", "rollout_pi05_v05.py")}),
}
OPENPI = "215abfb217dbac7d5f1273282331b9b1866c0479"


def expected_hashes(rep):
    e = {n: sha(os.path.join(ROOT, "sim", n)) for n in SIM}
    for name, v in POLICIES[rep]["extra"].items():
        e[name] = v if re.fullmatch(r"[0-9a-f]{64}", v) else sha(os.path.join(ROOT, "sim", v))
    return e


def load(root):
    problems, frames, freezes = [], [], set()
    for rep, p in POLICIES.items():
        expected = expected_hashes(rep)
        for task, task_string in TASKS.items():
            for arm, (mode, sensing) in ARMS.items():
                for b in LEVELS:
                    stem = os.path.join(root, f"v05_{rep}_{task}_{arm}", f"b{b}")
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
                    want = {"rep": rep, "seed": str(p["seed"]), "arm": arm, "b": b, "task": task_string,
                            "n_episodes": str(n_req), "sensing": sensing or "none"}
                    if p["policy"]:
                        want.update(policy=p["policy"], openpi=OPENPI)
                    bad = {k: kv.get(k) for k, v in want.items() if kv.get(k) != v}
                    if bad:
                        problems.append(f"{name}: run record {bad}")
                    if not re.fullmatch(r"[0-9a-f]{40}", kv.get("freeze", "")):
                        problems.append(f"{name}: no freeze commit")
                    freezes.add(kv.get("freeze", ""))
                    d = load_checked(stem + ".csv")
                    if len(d) < n_req:
                        problems.append(f"{name}: {len(d)} episodes, {n_req} requested")
                    logged = d["comp_sensing"].fillna("").astype(str) if "comp_sensing" in d else pd.Series([""])
                    if set(d["compensation"].astype(str)) != {mode} or set(logged) != {sensing}:
                        problems.append(f"{name}: compensation or sensing column is wrong")
                    if p["policy"] and set(d["policy"].astype(str)) != {p["policy"]}:
                        problems.append(f"{name}: policy column is wrong")
                    if mode == "gap_pd":
                        for col, v in {**GAINS, "comp_backlash_scale": 1.0}.items():
                            if not (d[col].astype(float) == v).all():
                                problems.append(f"{name}: {col} is not {v}")
                    frames.append(d.assign(rep=rep, task=task, arm=arm, level=b))
    if len(freezes) > 1:
        problems.append(f"more than one freeze commit: {sorted(freezes)}")
    if problems:
        sys.exit("integrity checks failed; no outcome was read:\n  " + "\n  ".join(problems))
    return pd.concat(frames, ignore_index=True), freezes.pop()


def contrast(d, arm, levels, task=None, ref="none"):
    d = d[d["level"].isin(levels)]
    if task:
        d = d[d["task"] == task]
    a, c = d.loc[d["arm"] == arm, "true_success"], d.loc[d["arm"] == ref, "true_success"]
    return (c.mean(), len(c), a.mean(), len(a)) + diff_ci(int(a.sum()), len(a), int(c.sum()), len(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=os.path.join("results", "v05_R7R8"))
    a = ap.parse_args()
    d, freeze = load(a.root)
    d["true_success"] = d["true_success"].astype(bool)
    head = "| {} | {} (n) | {} (n) | Difference [95% CI] |"
    L = ["# v0.5: compensation with realistic sensing", "",
         f"{len(d)} episodes, 192 files, all integrity checks passed, freeze commit {freeze[:7]}.", ""]
    for rep, p in POLICIES.items():
        g = d[d["rep"] == rep]
        L += [f"## {p['name']} ({rep})", "", "### Primary: `good` sensing, success pooled over b = 0.3, 0.5", "",
              head.format("Task", "No compensation", "Compensated, `good`") + " CI low > 0 |", "|---|---|---|---|---|"]
        n_sup = 0
        for t in TASKS:
            r = contrast(g, "good", HIGH, t)
            n_sup += r[5] > 0
            L.append(fmt(t, r, f" {'yes' if r[5] > 0 else 'no'} |"))
        L += ["", f"Decision rule (at least 2 of 3 tasks): {n_sup} of 3 -> "
              f"**{'SUPPORTED' if n_sup >= 2 else 'NOT SUPPORTED'}**", "",
              "### Safety: b = 1e-4, three tasks pooled", "",
              head.format("", "No compensation", "Compensated, `good`"), "|---|---|---|---|"]
        r = contrast(g, "good", ["1e-4"])
        L += [fmt("all tasks", r), "", f"Margin -{MARGIN}: CI low {r[5]:+.3f} -> "
              f"**{'NON-INFERIOR' if r[5] > -MARGIN else 'NOT SHOWN NON-INFERIOR'}**", "",
              "### Secondary (no decision rule)", "", "Each arm minus no compensation, by task and level:", "",
              "| Task, b | exact | good | poor |", "|---|---|---|---|"]
        for t in TASKS:
            for b in LEVELS:
                cells = [contrast(g, arm, [b], t) for arm in ("exact", "good", "poor")]
                L.append(f"| {t}, {b} | " + " | ".join(f"{c[4]:+.3f} [{c[5]:+.3f}, {c[6]:+.3f}]" for c in cells) + " |")
        L += ["", "Pooled over tasks:", "", "| b | exact | good | poor |", "|---|---|---|---|"]
        for levels, label in ((["1e-4"], "1e-4"), (["0.1"], "0.1"), (HIGH, "0.3 and 0.5")):
            cells = [contrast(g, arm, levels) for arm in ("exact", "good", "poor")]
            L.append(f"| {label} | " + " | ".join(f"{c[4]:+.3f} [{c[5]:+.3f}, {c[6]:+.3f}]" for c in cells) + " |")
        L += ["", "`good` minus `exact` (cost of realistic sensing), pooled over b = 0.3, 0.5:", "",
              head.format("Task", "exact", "good"), "|---|---|---|---|"]
        for t in TASKS:
            L.append(fmt(t, contrast(g, "good", HIGH, t, ref="exact")))
        L.append("")
    text = "\n".join(L) + "\n"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
