"""Analysis of rig trials (H1 characterization, linearity, H3 reversal schedules).

  python analyze_rig.py ../data/raw            -> ../data/results/{trials.csv, h1_summary.csv,
                                                  h3_summary.csv, report.md, *.png}

Conventions
  servo_deg  servo output (horn side), from the XL330's encoder, relative to home
  load_deg   rotor (load side), from the MT6835, unwrapped, sign-aligned to the servo, arbitrary offset
  delta      servo_deg - load_deg. Moving +, the driver pushes the rotor from below and delta sits at
             +gap/2 (+ compliance); moving -, at -gap/2. The free play is the difference of the two
             plateaus, so the arbitrary encoder offset cancels.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ENC_COUNTS = 1 << 21


# ------------------------------------------------------------------ loading
def load_trial(csv_path):
    df = pd.read_csv(csv_path)
    with open(csv_path[:-4] + ".json") as f:
        meta = json.load(f)
    load = np.degrees(np.unwrap(df["enc_raw"].to_numpy() * 2 * np.pi / ENC_COUNTS))
    run = (df["phase"] == "run").to_numpy()
    slope = np.polyfit(df["servo_deg"].to_numpy()[run], load[run], 1)[0]
    if slope < 0:
        load = -load
    df["load_deg"] = load
    meta["enc_slope"] = abs(float(slope))
    return df, meta


def segments(goal, min_step=1e-6):
    """Indices where the commanded direction changes, plus start and end."""
    d = np.diff(goal)
    s = np.sign(np.where(np.abs(d) > min_step, d, 0))
    for i in range(1, len(s)):                       # carry direction through flat spots
        if s[i] == 0:
            s[i] = s[i - 1]
    for i in range(len(s) - 2, -1, -1):
        if s[i] == 0:
            s[i] = s[i + 1]
    rev = np.where(s[1:] != s[:-1])[0] + 1
    return np.concatenate([[0], rev, [len(goal) - 1]]), np.concatenate([s, s[-1:]])


# ------------------------------------------------------------------ H1: free play
def free_play(df, settle_deg=8.0):
    """Plateau method (primary) and lost-motion-at-reversal method (cross-check)."""
    r = df[df["phase"] == "run"].reset_index(drop=True)
    goal, servo, load = r["goal_deg"].to_numpy(), r["servo_deg"].to_numpy(), r["load_deg"].to_numpy()
    delta = servo - load
    bounds, direction = segments(goal)
    settled = np.zeros(len(r), bool)
    for a, b in zip(bounds[:-1], bounds[1:]):
        moved = np.abs(goal[a:b] - goal[a])
        settled[a:b] = moved >= settle_deg
    plus, minus = settled & (direction > 0), settled & (direction < 0)
    if plus.sum() < 20 or minus.sum() < 20:
        return {"free_play_deg": np.nan, "n_plus": int(plus.sum()), "n_minus": int(minus.sum())}
    gap = float(np.median(delta[plus]) - np.median(delta[minus]))
    # per reversal pair: plateau difference between consecutive segments
    per = []
    segs = list(zip(bounds[:-1], bounds[1:]))
    for (a1, b1), (a2, b2) in zip(segs[:-1], segs[1:]):
        m1, m2 = settled[a1:b1], settled[a2:b2]
        if m1.sum() > 10 and m2.sum() > 10:
            d1, d2 = np.median(delta[a1:b1][m1]), np.median(delta[a2:b2][m2])
            per.append(abs(d1 - d2))
    # lost motion: servo travel from its turning point until the load starts moving the new way
    lost = []
    for (a1, b1), (a2, b2) in zip(segs[:-1], segs[1:]):
        s = direction[a2]                              # new direction
        w0, w1 = max(a1, a2 - (b1 - a1) // 2), b2      # window around the reversal
        sv, ld = servo[w0:w1], load[w0:w1]
        i_sv = int(np.argmax(-s * sv))                 # servo turning point (old-direction extreme)
        i_ld = int(np.argmax(-s * ld))                 # load turning point
        after = np.where(s * (ld[i_ld:] - ld[i_ld]) > 0.05)[0]
        if len(after):
            j = i_ld + after[0]
            lost.append(s * (sv[j] - sv[i_sv]))
    return {"free_play_deg": gap, "free_play_sd_per_reversal": float(np.std(per, ddof=1)) if len(per) > 1 else np.nan,
            "n_reversal_pairs": len(per), "lost_motion_deg": float(np.median(lost)) if lost else np.nan,
            "plateau_noise_deg": float(np.std(delta[plus] - np.median(delta[plus])))}


# ------------------------------------------------------------------ linearity
def linearity(df):
    """Encoder vs servo over the forward pass: residual after removing offset and a linear fit."""
    r = df[df["phase"] == "run"].reset_index(drop=True)
    goal = r["goal_deg"].to_numpy()
    bounds, direction = segments(goal)
    a, b = bounds[0], bounds[1]
    x, y = r["servo_deg"].to_numpy()[a:b], r["load_deg"].to_numpy()[a:b]
    keep = np.abs(x - x[0]) > 15                     # skip the start
    x, y = x[keep], y[keep]
    p = np.polyfit(x, y, 1)
    res = y - np.polyval(p, x)
    th = np.radians(x)
    A = np.column_stack([np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th), np.ones_like(th)])
    coef, *_ = np.linalg.lstsq(A, res, rcond=None)
    return {"lin_scale": float(p[0]), "lin_resid_pp_deg": float(np.ptp(res)),
            "lin_resid_rms_deg": float(np.sqrt(np.mean(res ** 2))),
            "lin_1st_harmonic_deg": float(np.hypot(coef[0], coef[1])),
            "lin_2nd_harmonic_deg": float(np.hypot(coef[2], coef[3]))}


# ------------------------------------------------------------------ H3: reversal schedules
def _extreme_travel(x, idx_rev, half_win):
    """Path length through the turning points of x near each commanded reversal."""
    pts = [x[0]]
    for k in idx_rev:
        a, b = max(0, k - half_win), min(len(x), k + half_win)
        seg = x[a:b]
        prev = pts[-1]
        pts.append(seg.max() if seg.max() - prev > prev - seg.min() else seg.min())
    pts.append(x[-1])
    return float(np.sum(np.abs(np.diff(pts))))


def h3_metrics(df, meta):
    r = df[df["phase"] == "run"].reset_index(drop=True)
    goal, servo, load = r["goal_deg"].to_numpy(), r["servo_deg"].to_numpy(), r["load_deg"].to_numpy()
    cur = r["servo_current_mA"].to_numpy()
    rate = meta["rate_hz"]
    load_s = pd.Series(load).rolling(5, center=True, min_periods=1).median().to_numpy()
    bounds, _ = segments(goal)
    rev = bounds[1:-1]
    seg_len = np.median(np.diff(bounds)) if len(bounds) > 2 else len(goal)
    half = int(max(3, 0.45 * seg_len))
    servo_travel = _extreme_travel(servo, rev, half)
    load_travel = _extreme_travel(load_s, rev, half)
    n_rev = len(rev)
    lost_per_rev = (servo_travel - load_travel) / n_rev if n_rev else np.nan
    track = goal - load
    win = int(0.3 * rate)
    peaks = [np.max(np.abs(cur[k:k + win])) for k in rev if k + win <= len(cur)]
    return {"servo_travel_deg": servo_travel, "load_travel_deg": load_travel,
            "travel_deficit": 1 - load_travel / servo_travel, "n_reversals": n_rev,
            "lost_motion_per_reversal_deg": lost_per_rev,
            "tracking_rms_deg": float(np.std(track)), "current_rms_mA": float(np.sqrt(np.mean(cur ** 2))),
            "current_peak_after_reversal_mA": float(np.median(peaks)) if peaks else np.nan}


# ------------------------------------------------------------------ driver
def analyze(raw_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for csv_path in sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True)):
        if not os.path.exists(csv_path[:-4] + ".json"):
            continue
        df, meta = load_trial(csv_path)
        row = {k: meta.get(k) for k in ("trial_id", "simulated", "servo_id", "level", "load", "session", "rep",
                                        "profile", "rate_hz", "loop_dt_ms_median", "enc_crc_fail_fraction",
                                        "enc_slope")}
        row["late_fraction"] = meta.get("late_ticks", 0) / max(1, meta.get("n_run_samples", 1))
        row.update({f"profile_{k}": v for k, v in meta.get("profile_params", {}).items()})
        if meta["profile"] == "char":
            row.update(free_play(df))
        elif meta["profile"] == "linearity":
            row.update(linearity(df))
        elif meta["profile"].startswith("h3"):
            row.update(h3_metrics(df, meta))
        rows.append(row)
    if not rows:
        sys.exit(f"no trials found in {raw_dir}")
    trials = pd.DataFrame(rows)
    trials.to_csv(os.path.join(out_dir, "trials.csv"), index=False)
    n_s0 = int((trials["session"] == "S0").sum())
    trials = trials[trials["session"] != "S0"]           # S0 = bring-up; listed in trials.csv only
    report = ["# Rig results", "", f"{len(trials)} trials from `{raw_dir}`" +
              (" (includes SIMULATED trials)" if trials["simulated"].any() else "") +
              (f"; {n_s0} bring-up (S0) trial(s) excluded from the tables" if n_s0 else ""), ""]

    # pre-registered exclusions (protocols.md): these trials must be re-run
    reasons = []
    for _, x in trials.iterrows():
        why = []
        if not 0.95 <= x["enc_slope"] <= 1.05:
            why.append(f"encoder/servo scale {x['enc_slope']:.3f}")
        if x["late_fraction"] > 0.05:
            why.append(f"{x['late_fraction']:.1%} late ticks")
        if x["enc_crc_fail_fraction"] > 0.01:
            why.append(f"{x['enc_crc_fail_fraction']:.1%} CRC failures")
        reasons.append("; ".join(why))
    trials = trials.assign(excluded=reasons)
    excl = trials[trials["excluded"] != ""]
    if len(excl):
        report += ["## Excluded trials (re-run these)", ""] + \
                  [f"- `{x.trial_id}`: {x.excluded}" for _, x in excl.iterrows()] + [""]
    trials = trials[trials["excluded"] == ""]

    ch = trials[trials["profile"] == "char"]
    if len(ch):
        h1 = ch.groupby(["level", "servo_id", "session"]).agg(
            free_play_deg=("free_play_deg", "mean"), lost_motion_deg=("lost_motion_deg", "mean"),
            sd_per_reversal=("free_play_sd_per_reversal", "mean")).reset_index()
        h1.to_csv(os.path.join(out_dir, "h1_summary.csv"), index=False)
        report += ["## H1: measured free play", "",
                   "| level | servo | session | free play (deg) | lost motion (deg) | SD over reversals |",
                   "|---|---|---|---|---|---|"]
        for _, x in h1.iterrows():
            report.append(f"| {x.level} | {x.servo_id} | {x.session} | {x.free_play_deg:.3f} | "
                          f"{x.lost_motion_deg:.3f} | {x.sd_per_reversal:.3f} |")
        report.append("")
        # repeatability across sessions (reassembly) and spread across servos
        rep = []
        for lv, g in h1.groupby("level"):
            piv = g.pivot_table(index="servo_id", columns="session", values="free_play_deg")
            within = np.nan
            if piv.shape[1] >= 2:
                d = piv.iloc[:, 0] - piv.iloc[:, 1]
                within = float(np.sqrt(np.nanmean(d ** 2) / 2))
            rep.append((lv, g["free_play_deg"].mean(), within, g.groupby("servo_id")["free_play_deg"].mean().std(ddof=1)))
        report += ["| level | mean free play (deg) | reassembly repeatability SD (deg) | servo-to-servo SD (deg) |",
                   "|---|---|---|---|"]
        report += [f"| {lv} | {m:.3f} | {w:.3f} | {s:.3f} |" for lv, m, w, s in rep]
        report.append("")
        # rig-validity criteria (protocols.md, H1)
        mono = all(np.all(np.diff(g.sort_values("level")["free_play_deg"].to_numpy()) > 0)
                   for _, g in h1.groupby(["servo_id", "session"]) if g["level"].nunique() == 4)
        sd = {lv: w for lv, _, w, _ in rep}
        means = {lv: m for lv, m, _, _ in rep}
        c2 = ("L3" in means and "L2" in means and np.isfinite(sd.get("L3", np.nan))
              and means["L3"] - means["L2"] > 4 * max(sd.get("L3", 0), sd.get("L2", 0)))
        li_ = trials[trials["profile"] == "linearity"]
        c3 = len(li_) > 0 and bool((li_["lin_resid_pp_deg"] < 0.5).all())
        report += ["Rig-validity criteria (H1):",
                   f"- free play increases L0 < L1 < L2 < L3 for every servo and session: {'yes' if mono else 'NO'}",
                   f"- L3 - L2 > 4 x reassembly SD: {'yes' if c2 else 'NO / not enough sessions yet'}",
                   f"- encoder residual p-p < 0.5 deg in every linearity trial: {'yes' if c3 else 'NO / no linearity trial yet'}",
                   ""]

    li = trials[trials["profile"] == "linearity"]
    if len(li):
        report += ["## Encoder linearity (forward pass, residual after a linear fit)", "",
                   "| servo | session | residual p-p (deg) | 1st harmonic (deg) | scale |", "|---|---|---|---|---|"]
        report += [f"| {x.servo_id} | {x.session} | {x.lin_resid_pp_deg:.3f} | {x.lin_1st_harmonic_deg:.3f} | "
                   f"{x.lin_scale:.4f} |" for _, x in li.iterrows()]
        report.append("")

    h3 = trials[trials["profile"].astype(str).str.startswith("h3")]
    if len(h3):
        h3.to_csv(os.path.join(out_dir, "h3_summary.csv"), index=False)
        report += h3_report(h3, ch)

    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report))
    make_plots(raw_dir, out_dir, trials)
    return trials


def h3_report(h3, ch):
    import statsmodels.formula.api as smf
    out = ["## H3: reversal schedule at matched travel, duration and speed", ""]
    g = h3.groupby(["load", "profile_speed", "profile_K"]).agg(
        n=("travel_deficit", "size"), deficit=("travel_deficit", "mean"),
        lost=("lost_motion_per_reversal_deg", "mean"), cur=("current_rms_mA", "mean")).reset_index()
    out += ["| load | speed (deg/s) | K (segments) | n | travel deficit | lost motion per reversal (deg) | RMS current (mA) |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| {x.load} | {x.profile_speed:g} | {int(x.profile_K)} | {x.n} | {x.deficit:.4f} | {x.lost:.3f} | {x.cur:.0f} |"
            for _, x in g.iterrows()]
    out.append("")
    for (load, speed), d in h3.groupby(["load", "profile_speed"]):
        if d["n_reversals"].nunique() < 2:
            continue
        formula = "travel_deficit ~ n_reversals" + (" + C(servo_id)" if d["servo_id"].nunique() > 1 else "")
        m = smf.ols(formula, d).fit()
        b, lo, hi = m.params["n_reversals"], *m.conf_int().loc["n_reversals"]
        line = (f"- load {load}, {speed:g} deg/s: deficit slope per reversal {b:.2e} "
                f"[{lo:.2e}, {hi:.2e}], p = {m.pvalues['n_reversals']:.2g}")
        gap = ch[(ch["level"] == d["level"].iloc[0])]["free_play_deg"].mean() if len(ch) else np.nan
        travel = d["profile_travel"].iloc[0]
        if np.isfinite(gap):
            line += f"; kinematic prediction (free play / travel) {gap / travel:.2e}, ratio {b / (gap / travel):.2f}"
        out.append(line)
    out.append("")
    return out


def make_plots(raw_dir, out_dir, trials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ch = trials[trials["profile"] == "char"]
    if len(ch):
        design = {"L0": 0.40, "L1": 1.15, "L2": 2.86, "L3": 5.73}
        fig, ax = plt.subplots(figsize=(5, 4.5))
        for sid, g in ch.groupby("servo_id"):
            ax.scatter([design.get(l, np.nan) for l in g["level"]], g["free_play_deg"], label=f"servo {sid}", s=25)
        lim = [0, 7]
        ax.plot(lim, lim, "k--", lw=1, label="measured = designed")
        ax.set_xlabel("designed free play (deg)"); ax.set_ylabel("measured free play (deg)")
        ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "h1_designed_vs_measured.png"), dpi=130)
        tid = ch.sort_values("level").iloc[-1]["trial_id"]
        df, _ = load_trial(os.path.join(raw_dir, tid + ".csv") if os.path.exists(os.path.join(raw_dir, tid + ".csv"))
                           else glob.glob(os.path.join(raw_dir, "**", tid + ".csv"), recursive=True)[0])
        r = df[df["phase"] == "run"]
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.plot(r["servo_deg"], r["servo_deg"] - r["load_deg"] - np.median(r["servo_deg"] - r["load_deg"]), lw=0.6)
        ax.set_xlabel("servo angle (deg)"); ax.set_ylabel("servo - load, centred (deg)")
        ax.set_title(f"hysteresis loop: {tid}", fontsize=8); ax.grid(alpha=.3); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "h1_hysteresis_example.png"), dpi=130)
    h3 = trials[trials["profile"].astype(str).str.startswith("h3")]
    if len(h3):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for (load, speed), g in h3.groupby(["load", "profile_speed"]):
            ax.scatter(g["n_reversals"], g["travel_deficit"] * 100, label=f"{load}, {speed:g} deg/s", s=20)
        ax.set_xlabel("reversals per trial (same travel, duration, speed)"); ax.set_ylabel("load travel deficit (%)")
        ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "h3_deficit_vs_reversals.png"), dpi=130)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "data", "raw")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "data", "results")
    analyze(raw, out)
