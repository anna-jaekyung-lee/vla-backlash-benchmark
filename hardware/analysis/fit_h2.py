"""H2a analysis (hardware/protocol-h2.md): does the simulation's transmission model, with or without
Coulomb friction, predict the rig's rotor from its horn?

  python hardware/analysis/fit_h2.py <data dir> <out dir> --inertia <rotor inertia, kg m^2>

Steps, all fixed before any H2 data:
1. Trials are grouped by servo and session. The run phase is used; the horn is the servo angle,
   smoothed by a centered 5-sample moving average (its encoder steps are 0.088 deg); the rotor is the
   external encoder.
2. Skew between the two streams, per session, from steady contact at two speeds. A rotor stream
   lagging by s widens the measured free play by 2 v s at horn speed v, so
   s = (b(v2) - b(v1)) / (2 (v2 - v1)), with b the plateau difference (samples at least 8 deg past a
   turning point, as in H1): `char` at 10 deg/s against the fast triangle at 45 deg/s, per level,
   median over levels; in sessions without them, the H3 schedule K=4 at 15 against 45 deg/s. The
   rotor stream is shifted by s in every trial of the session. (A velocity cross-correlation over
   contact samples, the first plan, was biased by 2-8 ms on the simulated rig by impact transients.)
3. Offset: per trial, the rotor is put in the horn's frame so that the contact plateaus (median of
   horn - rotor while moving + and while moving -) are symmetric about 0.
4. b per servo, session and level: the plateau difference in that session's `char` trial, after
   steps 2-3 (H1's estimator, applied to aligned streams).
5. Models P (play operator), S (inertia, spring-damper contact, viscous damping) and F (S plus
   Coulomb friction with sticking) simulate the rotor from the horn at 0.5 ms. S and F are fitted per
   servo and level by least squares on the session S3 chirp trials; the H3 trials (another session,
   L2) use the S3 L2 fit.
6. Held-out trials: fast triangles (`char_a25_v45`), replays (`replay-*`), H3 (`h3_*`, L2).
   Outcomes per trial: rotor-angle RMSE / b, and the gap-crossing time error (median over reversals
   of |predicted - measured| / measured).
7. Rules: adequacy (median RMSE/b <= 0.25 and median crossing error <= 0.25, held-out L1-L3 pooled);
   H2a per outcome (median F/S ratio < 0.8 and the upper bound of a 95% bootstrap CI over servos < 1).
   L0 is reported separately.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from replay import turning_points  # noqa: E402

DT_SIM = 5e-4
CROSS_THR_DEG = 0.05
TP_HYST_DEG = 0.3
ADEQUATE = 0.25
RATIO = 0.8
BOOT = 10000
SEED = 20261229
LEVELS_RULE = ("L1", "L2", "L3")
BOUNDS = {"k": (1.0, 200.0), "c": (1e-5, 1.0), "v": (1e-8, 1e-2), "T": (1e-5, 0.1)}


# ------------------------------------------------------------------ signals
def smooth(x, n=5):
    if len(x) < n:
        return np.asarray(x, float)
    k = np.ones(n) / n
    y = np.convolve(x, k, mode="same")
    h = n // 2
    y[:h], y[-h:] = x[:h], x[-h:]
    return y


def velocity(t, x):
    return np.gradient(smooth(x), t)


def contact_mask(horn, b_deg, h=TP_HYST_DEG):
    """Samples where the horn has moved at least b + 1 deg past its last turning point."""
    pts, _ = turning_points(horn, h)
    last = np.zeros(len(horn), int)
    for p in pts:
        last[p:] = p
    return np.abs(horn - horn[last]) >= b_deg + 1.0


def plateau_width(tr, settle_deg=8.0):
    """Measured free play (deg) of a trial with steady pushing: d+ - d- over samples at least
    settle_deg past a turning point (H1's plateau method), on the streams as logged."""
    t, horn, rotor = tr["t"], tr["horn"], tr["rotor"]
    pts, _ = turning_points(horn, TP_HYST_DEG)
    last = np.zeros(len(horn), int)
    for p in pts:
        last[p:] = p
    m = np.abs(horn - horn[last]) >= settle_deg
    v = velocity(t, horn)
    d = horn - rotor
    up, down = m & (v > 1.0), m & (v < -1.0)
    if up.sum() < 10 or down.sum() < 10:
        return math.nan
    return float(np.median(d[up]) - np.median(d[down]))


SKEW_PAIRS = [("char", "char_a25_v45_c5", 10.0, 45.0), ("h3_K4_v15", "h3_K4_v45", 15.0, 45.0)]


def estimate_skew(trs):
    """Rotor-stream lag (s) of a session: the rotor logged at t is the rotor at t - skew."""
    for slow, fast, v1, v2 in SKEW_PAIRS:
        est = []
        for lv in sorted({tr["level"] for tr in trs}):
            w1 = [plateau_width(tr) for tr in trs if tr["level"] == lv and tr["tag"] == slow]
            w2 = [plateau_width(tr) for tr in trs if tr["level"] == lv and tr["tag"] == fast]
            if w1 and w2:
                est.append((np.nanmedian(w2) - np.nanmedian(w1)) / (2 * (v2 - v1)))
        est = [e for e in est if not math.isnan(e)]
        if est:
            return float(np.median(est))
    return math.nan


def align(tr, skew):
    tr = dict(tr)
    tr["rotor"] = np.interp(tr["t"] + skew, tr["t"], tr["rotor"])
    return tr


def plateaus(t, horn, rotor, b_guess):
    """Medians of horn - rotor in contact while the horn moves + and -."""
    m = contact_mask(horn, b_guess)
    v = velocity(t, horn)
    d = horn - rotor
    up, down = m & (v > 1.0), m & (v < -1.0)
    if up.sum() < 10 or down.sum() < 10:
        return math.nan, math.nan
    return float(np.median(d[up])), float(np.median(d[down]))


def center(tr, b_guess):
    """Rotor in the horn's frame: contact plateaus symmetric about 0."""
    dp, dm = plateaus(tr["t"], tr["horn"], tr["rotor"], b_guess)
    tr = dict(tr)
    tr["rotor"] = tr["rotor"] + 0.5 * (dp + dm)
    return tr


def free_play(tr, b_guess=1.0):
    """Plateau difference, iterated once with its own estimate for the contact mask."""
    b = b_guess
    for _ in range(2):
        dp, dm = plateaus(tr["t"], tr["horn"], tr["rotor"], b)
        b = dp - dm
    return float(b)


# ------------------------------------------------------------------ models
def simulate(t, horn_deg, rotor0_deg, b_deg, J, model, p=None, dt=DT_SIM):
    """Rotor angle (deg) at times t, from the horn angle. model: P, S or F; p: dict(k, c, v, T)."""
    if model == "P":
        out = np.empty(len(horn_deg))
        g = 0.5 * b_deg
        r = rotor0_deg
        for i, h in enumerate(horn_deg):
            r = min(max(r, h - g), h + g)
            out[i] = r
        return out
    tt = np.arange(t[0], t[-1] + dt / 2, dt)
    h = np.radians(np.interp(tt, t, horn_deg))
    hv = np.gradient(h, dt).tolist()
    h = h.tolist()
    k, c, v = p["k"], p["c"], p["v"]
    T = p.get("T", 0.0) if model == "F" else 0.0
    g = math.radians(b_deg) / 2
    q, w = math.radians(rotor0_deg), 0.0
    out = [0.0] * len(tt)
    inv = dt / J
    for i in range(len(tt)):
        d = h[i] - q
        if d > g:
            tau = k * (d - g) + c * (hv[i] - w)
            tau = tau if tau > 0 else 0.0
        elif d < -g:
            tau = k * (d + g) + c * (hv[i] - w)
            tau = tau if tau < 0 else 0.0
        else:
            tau = 0.0
        if T > 0 and -1e-4 < w < 1e-4 and -T <= tau <= T:
            w = 0.0
        else:
            fr = T * (1 if w > 0 else -1 if w < 0 else (1 if tau > 0 else -1)) if T > 0 else 0.0
            wn = w + (tau - fr - v * w) * inv
            if T > 0 and w != 0 and wn * w < 0:
                wn = 0.0
            w = wn
        q += w * dt
        out[i] = q
    return np.degrees(np.interp(t, tt, out))


PARAMS = {"S": ["k", "c", "v"], "F": ["k", "c", "v", "T"]}
# Multi-start: k is weakly identified and the fit has local minima (a single start found k = 140
# for a stand-in with k = 20). S starts from this grid; F from S's best with three frictions, and
# from the grid's middle with the stand-in's friction.
START_GRID = [dict(k=k, c=0.02, v=v, T=1e-3) for k in (10.0, 40.0, 150.0) for v in (2e-5, 1e-3)]


def fit(trials, b_deg, J, model, starts=None):
    """Least squares on the rotor angle over the training trials; returns (params, rms/b)."""
    from scipy.optimize import least_squares
    names = PARAMS[model]
    lo = np.log([BOUNDS[n][0] for n in names])
    hi = np.log([BOUNDS[n][1] for n in names])

    def res(x):
        p = dict(zip(names, np.exp(x)))
        r = [(simulate(tr["t"], tr["horn"], tr["rotor"][0], b_deg, J, model, p) - tr["rotor"]) / b_deg
             for tr in trials]
        return np.concatenate(r)

    starts = starts or START_GRID
    best = None
    for s in starts:
        x0 = np.clip(np.log([s[n] for n in names]), lo + 1e-6, hi - 1e-6)
        r = least_squares(res, x0, bounds=(lo, hi), diff_step=0.05, max_nfev=40, x_scale=1.0)
        if best is None or r.cost < best.cost:
            best = r
    p = dict(zip(names, np.exp(best.x)))
    return p, float(np.sqrt(np.mean(best.fun ** 2)))


# ------------------------------------------------------------------ outcomes
def crossings(t, horn, rotor, b_deg, pts=None):
    """At each horn turning point with excursions of at least 2b on both sides: (index, crossing
    time, coast). Crossing ends when the rotor has moved CROSS_THR_DEG in the new direction beyond its
    extreme after the turning point; coast is the rotor's travel to that extreme, over b."""
    if pts is None:
        pts, _ = turning_points(horn, TP_HYST_DEG)
    out = []
    for j, i in enumerate(pts):
        prev = pts[j - 1] if j > 0 else 0
        nxt = pts[j + 1] if j + 1 < len(pts) else len(horn) - 1
        if abs(horn[i] - horn[prev]) < 2 * b_deg or abs(horn[nxt] - horn[i]) < 2 * b_deg:
            continue
        old = 1.0 if horn[i] > horn[prev] else -1.0
        seg = rotor[i:nxt + 1]
        ext = old * np.maximum.accumulate(old * seg)
        moved = (-old) * (seg - ext) >= CROSS_THR_DEG
        if not moved.any():
            out.append((i, math.nan, math.nan))
            continue
        e = int(np.argmax(moved))
        out.append((i, float(t[i + e] - t[i]), float(abs(ext[e] - seg[0]) / b_deg)))
    return out


def outcomes(tr, pred, b_deg):
    rmse = float(np.sqrt(np.mean((pred - tr["rotor"]) ** 2)) / b_deg)
    pts, _ = turning_points(tr["horn"], TP_HYST_DEG)
    meas = crossings(tr["t"], tr["horn"], tr["rotor"], b_deg, pts)
    model = {i: ct for i, ct, _ in crossings(tr["t"], tr["horn"], pred, b_deg, pts)}
    errs = [abs(model.get(i, math.nan) - ct) / ct for i, ct, _ in meas if ct and not math.isnan(ct)]
    errs = [e for e in errs if not math.isnan(e)]
    cross = float(np.median(errs)) if errs else math.nan
    return rmse, cross, [c for _, _, c in meas if not math.isnan(c)]


def cluster_ci(values, n=BOOT, seed=SEED):
    """95% CI of the median, resampling servos (each brings all its values). values: {servo: [..]}."""
    servos = [s for s in values if len(values[s])]
    rng = np.random.default_rng(seed)
    meds = []
    for _ in range(n):
        pick = rng.integers(0, len(servos), len(servos))
        meds.append(np.median(np.concatenate([values[servos[i]] for i in pick])))
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


# ------------------------------------------------------------------ loading and the full analysis
def load_trials(data_dir):
    from analyze_rig import load_trial
    trials = []
    for js in sorted(glob.glob(os.path.join(data_dir, "s*_L*_*.json"))):
        df, meta = load_trial(js[:-5] + ".csv")
        run = df[df["phase"] == "run"]
        trials.append(dict(id=meta["trial_id"], servo=int(meta["servo_id"]), level=meta["level"], session=meta["session"],
                           tag=meta["profile"].replace(".", "p"), rate=meta.get("rate_hz"), t=run["t"].to_numpy(float),
                           horn=smooth(run["servo_deg"].to_numpy(float)), rotor=run["load_deg"].to_numpy(float)))
    return trials


def kind(tag):
    if tag == "char":
        return "char"
    if tag == "chirp":
        return "train"
    if tag.startswith("char_a25_v45_c5") or tag.startswith("replay-") or tag.startswith("h3_"):
        return "heldout"
    return "other"


def prepare(trials):
    """Skew per session, offsets, b per servo/session/level. Returns (trials, skews, b)."""
    by_session = {}
    for tr in trials:
        by_session.setdefault((tr["servo"], tr["session"]), []).append(tr)
    skews, b, out = {}, {}, []
    for key, trs in by_session.items():
        chars = {tr["level"]: tr for tr in trs if kind(tr["tag"]) == "char"}
        skew = estimate_skew(trs)
        skews[key] = skew
        if math.isnan(skew):
            continue
        for lv, tr in chars.items():
            b[key + (lv,)] = plateau_width(align(tr, skew))
        for tr in trs:
            bb = b.get(key + (tr["level"],))
            if bb is None or math.isnan(bb):
                continue
            a = center(align(tr, skew), bb)
            a["b"] = bb
            out.append(a)
    return out, skews, b


def chirp_coverage(tr):
    pts, _ = turning_points(tr["horn"], TP_HYST_DEG)
    ex = np.abs(np.diff(tr["horn"][pts])) if len(pts) > 1 else np.zeros(0)
    return float(np.mean(ex >= 2 * tr["b"])) if len(ex) else math.nan


def analyze(data_dir, J, fit_session="S3", log=print):
    trials, skews, b = prepare(load_trials(data_dir))
    fits = {}
    for (servo, level) in sorted({(tr["servo"], tr["level"]) for tr in trials}):
        train = [tr for tr in trials if tr["servo"] == servo and tr["level"] == level
                 and tr["session"] == fit_session and kind(tr["tag"]) == "train"]
        if not train:
            continue
        bb = train[0]["b"]
        pS, rS = fit(train, bb, J, "S")
        pF, rF = fit(train, bb, J, "F", starts=[dict(pS, T=T) for T in (1e-4, 1e-3, 1e-2)]
                     + [dict(k=40.0, c=0.02, v=2e-5, T=4e-3)])
        fits[(servo, level)] = dict(S=pS, F=pF, train_rms=dict(S=rS, F=rF),
                                    coverage=[chirp_coverage(tr) for tr in train])
        log(f"fit servo {servo} {level}: S {rS:.3f} b, F {rF:.3f} b")
    rows = []
    for tr in trials:
        if kind(tr["tag"]) != "heldout" or (tr["servo"], tr["level"]) not in fits:
            continue
        f = fits[(tr["servo"], tr["level"])]
        row = dict(id=tr["id"], servo=tr["servo"], level=tr["level"], session=tr["session"], tag=tr["tag"], b=tr["b"])
        for m in ("P", "S", "F"):
            pred = simulate(tr["t"], tr["horn"], tr["rotor"][0], tr["b"], J, m, f.get(m))
            rmse, cross, coast = outcomes(tr, pred, tr["b"])
            row[f"rmse_{m}"], row[f"cross_{m}"] = rmse, cross
        row["coast"] = float(np.median(coast)) if coast else math.nan
        rows.append(row)
    return dict(trials=trials, skews=skews, b=b, fits=fits, rows=rows)


def decide(rows):
    """The protocol's rules on held-out rows at L1-L3."""
    r = [x for x in rows if x["level"] in LEVELS_RULE]
    res = {}
    for m in ("P", "S", "F"):
        rm = np.nanmedian([x[f"rmse_{m}"] for x in r]) if r else math.nan
        cr = np.nanmedian([x[f"cross_{m}"] for x in r]) if r else math.nan
        res[f"adequate_{m}"] = bool(rm <= ADEQUATE and cr <= ADEQUATE)
        res[f"median_rmse_{m}"], res[f"median_cross_{m}"] = float(rm), float(cr)
    for out in ("rmse", "cross"):
        vals = {}
        for x in r:
            s, f = x[f"{out}_S"], x[f"{out}_F"]
            if s and not math.isnan(s) and not math.isnan(f):
                vals.setdefault(x["servo"], []).append(f / s)
        allv = np.concatenate([np.asarray(v) for v in vals.values()]) if vals else np.zeros(0)
        med = float(np.median(allv)) if len(allv) else math.nan
        lo, hi = cluster_ci({k: np.asarray(v) for k, v in vals.items()}) if vals else (math.nan, math.nan)
        res[f"ratio_{out}"] = (med, lo, hi)
        res[f"H2a_{out}"] = bool(med < RATIO and hi < 1)
    return res


def report(a, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows, d = a["rows"], decide(a["rows"])
    L = ["# H2a: the simulation's transmission model against the rig\n",
         "Skew (rotor stream lag, ms) by servo and session: "
         + ", ".join(f"s{s} {ss}: {1000 * v:+.2f}" for (s, ss), v in sorted(a["skews"].items())),
         "\nFree play b (deg): " + ", ".join(f"s{s} {ss} {lv}: {v:.3f}" for (s, ss, lv), v in sorted(a["b"].items())),
         "\n## Fits (S3 chirp)\n", "| Servo | Level | chirp coverage | S: k, c, v | F: k, c, v, T | train rms/b S, F |",
         "|---|---|---|---|---|---|"]
    for (s, lv), f in sorted(a["fits"].items()):
        S, F = f["S"], f["F"]
        L.append(f"| {s} | {lv} | {', '.join(f'{c:.2f}' for c in f['coverage'])} | {S['k']:.3g}, {S['c']:.3g}, {S['v']:.3g} "
                 f"| {F['k']:.3g}, {F['c']:.3g}, {F['v']:.3g}, {F['T']:.3g} | {f['train_rms']['S']:.3f}, {f['train_rms']['F']:.3f} |")
    L += ["\n## Held-out trials\n", "| Level | n | RMSE/b P, S, F | crossing error P, S, F | coast/b |", "|---|---|---|---|---|"]
    for lv in ("L0", "L1", "L2", "L3"):
        r = [x for x in rows if x["level"] == lv]
        if r:
            med = lambda k: np.nanmedian([x[k] for x in r])  # noqa: E731
            L.append(f"| {lv} | {len(r)} | {med('rmse_P'):.3f}, {med('rmse_S'):.3f}, {med('rmse_F'):.3f} | "
                     f"{med('cross_P'):.3f}, {med('cross_S'):.3f}, {med('cross_F'):.3f} | {med('coast'):.2f} |")
    L += ["\n## Rules (L1-L3 pooled; L0 above is descriptive)\n"]
    for m in ("P", "S", "F"):
        L.append(f"- {m}: median RMSE/b {d[f'median_rmse_{m}']:.3f}, crossing error {d[f'median_cross_{m}']:.3f}: "
                 f"{'adequate' if d[f'adequate_{m}'] else 'not adequate'}")
    for out, name in (("rmse", "rotor-angle error"), ("cross", "crossing-time error")):
        med, lo, hi = d[f"ratio_{out}"]
        L.append(f"- H2a, {name}: median F/S {med:.3f} [{lo:.3f}, {hi:.3f}] (bootstrap over servos): "
                 f"{'F improves on S' if d[f'H2a_{out}'] else 'not supported'}")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "h2a_summary.md"), "w") as f:
        f.write(text)
    with open(os.path.join(out_dir, "h2a_trials.json"), "w") as f:
        json.dump(rows, f, indent=1)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--inertia", type=float, required=True, help="rotor inertia, kg m^2 (weighed masses and CAD)")
    a = ap.parse_args()
    print(report(analyze(a.data_dir, a.inertia), a.out_dir))


if __name__ == "__main__":
    main()
