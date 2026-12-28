"""Shared pieces of the v0.3 monitor analysis: feature names, model fitting, tie-aware flagging.

The models are the frozen ladder's (held_out_model_ladder.py): logistic regressions, features
standardized with the fitting data's mean and SD (pandas, ddof = 1), backlash as level dummies
with the smallest level as the baseline.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
from monitor_intervention import GENERIC, STATE  # noqa: E402

WINDOW = 200
FEATURES = [f"prefix{WINDOW}_{v}" for v in GENERIC + STATE]   # order as in the ladder: generic, then state
GENERIC_FEATURES = FEATURES[:len(GENERIC)]                        # what any robot logs: actions, joints, end effector
DISPLACEMENT = f"prefix{WINDOW}_mean_abs_relative_displacement"  # motor-link gap; tracks b almost exactly


def fit_logit(df, features, levels=None):
    """Fit P(success) on standardized features (+ level dummies). Returns a JSON-able dict."""
    y = df["true_success"].astype(int).to_numpy()
    cols, spec = [], {"features": list(features)}
    if features:
        mean, std = df[features].mean(), df[features].std()
        Z = ((df[features] - mean) / std).to_numpy()
        spec.update(mean=mean.tolist(), std=std.tolist())
        cols.append(Z)
    if levels is not None:
        D = np.stack([np.isclose(df["backlash_rad"], lv, rtol=0, atol=1e-12) for lv in levels[1:]], axis=1)
        cols.append(D.astype(float))
        spec["levels"] = [float(lv) for lv in levels]
    X = sm.add_constant(np.hstack(cols) if cols else np.empty((len(df), 0)), has_constant="add")
    fit = sm.Logit(y, X).fit(disp=0, maxiter=300)
    p = np.asarray(fit.params)
    spec["const"] = float(p[0])
    k = len(features)
    spec["coef"] = p[1:1 + k].tolist()
    if levels is not None:
        spec["level_coef"] = [0.0] + p[1 + k:].tolist()
    return spec


def failure_risk(spec, df):
    """1 - P(success) for every row of df under a fitted spec."""
    eta = np.full(len(df), spec["const"])
    if spec["features"]:
        Z = (df[spec["features"]].to_numpy(float) - np.asarray(spec["mean"])) / np.asarray(spec["std"])
        eta = eta + Z @ np.asarray(spec["coef"])
    if "levels" in spec:
        b = df["backlash_rad"].to_numpy()
        for lv, c in zip(spec["levels"], spec["level_coef"]):
            hit = np.isclose(b, lv, rtol=0, atol=1e-12)
            eta = eta + c * hit
        known = np.zeros(len(b), bool)
        for lv in spec["levels"]:
            known |= np.isclose(b, lv, rtol=0, atol=1e-12)
        if not known.all():
            raise ValueError(f"backlash levels not in the fitted model: {sorted(set(b[~known]))}")
    return 1.0 - 1.0 / (1.0 + np.exp(-eta))


def flag_weights(risk, k):
    """Flag the k highest-risk episodes. Ties at the cut-off are flagged in equal part
    (expected value under random tie-breaking), so weights are in [0, 1] and sum to k."""
    risk = np.asarray(risk, float)
    n = len(risk)
    k = int(min(max(k, 0), n))
    w = np.zeros(n)
    if k == 0:
        return w
    cut = np.sort(risk)[::-1][k - 1]
    above = risk > cut
    tied = np.isclose(risk, cut, rtol=0, atol=1e-12) & ~above
    w[above] = 1.0
    w[tied] = (k - above.sum()) / tied.sum()
    return w


def recall_and_selective_success(risk, success, q):
    success = np.asarray(success, float)
    w = flag_weights(risk, int(round(q * len(success))))
    fails = 1.0 - success
    recall = float((w * fails).sum() / fails.sum())
    sel = float(((1 - w) * success).sum() / (1 - w).sum())
    return recall, sel


def load_monitor_json(path):
    with open(path) as f:
        return json.load(f)
