"""v0.3 analysis helpers: tie-aware flagging, recall, and the frozen model format."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from v03_monitor_lib import FEATURES, failure_risk, fit_logit, flag_weights, recall_and_selective_success

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def test_ties_at_the_cutoff_are_flagged_in_equal_part():
    w = flag_weights([3, 2, 2, 2, 1], 2)
    np.testing.assert_allclose(w, [1, 1 / 3, 1 / 3, 1 / 3, 0])
    assert w.sum() == pytest.approx(2)
    np.testing.assert_allclose(flag_weights([1, 1, 1, 1], 1), [0.25] * 4)
    assert flag_weights([5, 4], 0).sum() == 0


def test_recall_and_selective_success():
    risk = np.array([0.9, 0.8, 0.1, 0.2, 0.3])
    success = np.array([0, 1, 1, 0, 1])
    rec, sel = recall_and_selective_success(risk, success, 0.4)       # flags the top 2
    assert rec == pytest.approx(0.5)                                  # one of two failures
    assert sel == pytest.approx(2 / 3)


def test_constant_risk_gives_random_flagging():
    success = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    rec, _ = recall_and_selective_success(np.zeros(10), success, 0.2)
    assert rec == pytest.approx(0.2)


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(n, len(FEATURES))) * [1, 2, 3, 0.5, 1, 1, 1, 1] + 5, columns=FEATURES)
    d["backlash_rad"] = rng.choice([1e-4, 0.1, 0.3], n)
    eta = 1.0 + 0.8 * (d[FEATURES[0]] - 5) - 3 * d["backlash_rad"]
    d["true_success"] = rng.random(n) < 1 / (1 + np.exp(-eta))
    return d


def test_fit_and_risk_match_statsmodels():
    d = _toy()
    spec = fit_logit(d, FEATURES, levels=[1e-4, 0.1, 0.3])
    Z = (d[FEATURES] - d[FEATURES].mean()) / d[FEATURES].std()
    D = pd.get_dummies(d["backlash_rad"], prefix="bl", drop_first=True).astype(float)
    X = sm.add_constant(pd.concat([Z, D], axis=1))
    ref = sm.Logit(d["true_success"].astype(int), X).fit(disp=0)
    np.testing.assert_allclose(failure_risk(spec, d), 1 - ref.predict(X), atol=1e-8)


def test_backlash_only_model_is_the_level_failure_rate():
    d = _toy()
    spec = fit_logit(d, [], levels=[1e-4, 0.1, 0.3])
    rate = 1 - d.groupby("backlash_rad")["true_success"].mean()
    np.testing.assert_allclose(failure_risk(spec, d), d["backlash_rad"].map(rate), atol=1e-6)


def test_unknown_level_is_an_error():
    d = _toy()
    spec = fit_logit(d, [], levels=[1e-4, 0.1, 0.3])
    with pytest.raises(ValueError):
        failure_risk(spec, d.assign(backlash_rad=0.2))


def test_sim_monitor_reproduces_analysis_risk(tmp_path):
    from monitor_intervention import MonitorModel
    d = _toy()
    spec = {"task": "t", "models": {"M_GS": fit_logit(d, FEATURES)},
            "online": {"model": "M_GS", "risk_threshold": 0.3}}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(spec))
    m = MonitorModel.from_json(path)
    np.testing.assert_allclose(m.failure_risk(d[FEATURES].to_numpy()), failure_risk(spec["models"]["M_GS"], d),
                               atol=1e-12)
    row = {f.split("_", 1)[1]: d[f].iloc[0] for f in FEATURES}
    assert m.failure_risk(row)[0] == pytest.approx(failure_risk(spec["models"]["M_GS"], d.iloc[:1])[0], abs=1e-12)


@pytest.mark.parametrize("task", ["scene3", "scene4", "livingroom2"])
def test_frozen_monitor_files(task):
    path = os.path.join(ROOT, "models", f"v03_monitor_{task}.json")
    with open(path) as f:
        spec = json.load(f)
    assert spec["models"]["M_GS"]["features"] == FEATURES
    assert spec["online"]["model"] == "M_GS" and spec["online"]["flag_rate"] == 0.2
    assert spec["fit_data"]["replicates"] == ["R1", "R2", "R3"]
    assert 0 < spec["online"]["risk_threshold"] < 1
    assert len(spec["fit_data"]["sha256"]) == 24


def test_frozen_monitors_were_fit_on_the_published_v02_files():
    manifest = {}
    for name in ("R1R2_sha256.txt", "R3_sha256.txt"):
        with open(os.path.join(ROOT, "data", "v02", name)) as f:
            for line in f:
                h, p = line.split()
                manifest[p] = h
    for task in ("scene3", "scene4", "livingroom2"):
        with open(os.path.join(ROOT, "models", f"v03_monitor_{task}.json")) as f:
            used = json.load(f)["fit_data"]["sha256"]
        assert used == {p: h for p, h in manifest.items() if p.split("/")[0].endswith(task)}


@pytest.mark.parametrize("task", ["scene3", "scene4", "livingroom2"])
def test_frozen_files_hold_the_motion_only_monitor(task):
    from v03_monitor_lib import DISPLACEMENT, GENERIC_FEATURES
    from monitor_intervention import MonitorModel
    path = os.path.join(ROOT, "models", f"v03_monitor_{task}.json")
    with open(path) as f:
        spec = json.load(f)
    assert spec["models"]["M_G"]["features"] == GENERIC_FEATURES
    assert spec["models"]["M_D"]["features"] == [DISPLACEMENT]
    thr = spec["online"]["risk_threshold_by_model"]
    assert thr["M_GS"] == spec["online"]["risk_threshold"]
    assert MonitorModel.from_json(path, "M_G").threshold == thr["M_G"]
    assert MonitorModel.from_json(path, "M_GS").threshold == thr["M_GS"]
