"""H2a analysis (analysis/fit_h2.py) and plan (scripts/run_plan.py h2) on the simulated rig."""
import filecmp
import glob
import hashlib
import json
import math
import os

import numpy as np
import pytest

import fit_h2
import h2sim
import replay
import run_plan

HW = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPLAY_DIR = os.path.join(HW, "profiles", "replay")
J = 8.6e-5                                           # the stand-in's rotor inertia


def _session(d, coulomb, viscous, skew=0.003):
    rep = os.path.join(REPLAY_DIR, "gr00t_scene3.csv")
    for servo in (1, 2, 3):
        for spec, r in [("char", 1), ("chirp:duration=15", 1), ("chirp:duration=15", 2),
                        ("char:amp=25,speed=45,cycles=5", 1), (f"replay:file={rep}", 1)]:
            h2sim.make_trial(str(d), servo, "L2", "S3", spec, r, coulomb=coulomb, viscous=viscous, skew=skew,
                             seed=10 * servo + r)
    return fit_h2.analyze(str(d), J, log=lambda *a: None)


@pytest.fixture(scope="module")
def friction(tmp_path_factory):
    return _session(tmp_path_factory.mktemp("fric"), coulomb=0.004, viscous=2e-5)


@pytest.fixture(scope="module")
def viscous(tmp_path_factory):
    return _session(tmp_path_factory.mktemp("visc"), coulomb=0.0, viscous=1e-3)


def test_skew_is_recovered_and_free_play_is_measured_after_alignment(tmp_path):
    for spec in ("char", "char:amp=25,speed=45,cycles=5"):
        h2sim.make_trial(str(tmp_path), 1, "L1", "S3", spec, 1, skew=0.005, seed=3)
    trs = fit_h2.load_trials(str(tmp_path))
    skew = fit_h2.estimate_skew(trs)
    assert skew == pytest.approx(0.005, abs=0.001)
    char = [t for t in trs if t["tag"] == "char"][0]
    assert fit_h2.plateau_width(fit_h2.align(char, skew)) == pytest.approx(1.15, abs=0.03)
    assert fit_h2.plateau_width(char) - 1.15 > 0.05            # unaligned: widened by 2 v s


def test_friction_on_the_load_is_found_and_measured(friction):
    d = fit_h2.decide(friction["rows"])
    assert d["H2a_rmse"] and d["H2a_cross"] and d["adequate_F"]
    for f in friction["fits"].values():
        assert f["F"]["T"] == pytest.approx(0.004, rel=0.2)
    assert all(abs(s - 0.003) < 0.001 for s in friction["skews"].values())
    assert all(abs(b - 2.86) < 0.05 for b in friction["b"].values())


def test_no_friction_is_found_on_a_viscous_load(viscous):
    d = fit_h2.decide(viscous["rows"])
    assert not d["H2a_rmse"] and not d["H2a_cross"] and d["adequate_S"]
    for f in viscous["fits"].values():
        assert f["S"]["v"] == pytest.approx(1e-3, rel=0.2)


def test_report_states_every_rule(friction, tmp_path):
    text = fit_h2.report(friction, str(tmp_path))
    for m in ("P", "S", "F"):
        assert f"- {m}: median RMSE/b" in text
    assert text.count("- H2a,") == 2
    rows = json.load(open(tmp_path / "h2a_trials.json"))
    assert {r["tag"] for r in rows} == {"char_a25_v45_c5", "replay-gr00t_scene3"}


def test_crossing_time_of_a_play_operator_is_gap_over_speed():
    t = np.arange(0, 4, 0.002)
    horn = 10 * (1 - np.abs((t % 2) - 1) * 2)          # triangle: +-10 deg, 20 deg/s
    rotor = fit_h2.simulate(t, horn, horn[0] - 1.0, 2.0, J, "P")
    cr = fit_h2.crossings(t, horn, rotor, 2.0)
    assert cr and all(ct == pytest.approx(2.0 / 20 + fit_h2.CROSS_THR_DEG / 20, abs=0.004) for _, ct, _ in cr)
    assert all(c == 0 for _, _, c in cr)               # a play operator does not coast


def test_cluster_bootstrap_resamples_servos():
    # Servo 3 has 5 of 105 trials: resampling trials, its values could never carry the median. Resampling
    # servos, all three draws are servo 3 one time in 27 (3.7%), so the interval reaches 2.0: three
    # servos give wide intervals, as the protocol says.
    lo, hi = fit_h2.cluster_ci({1: np.full(50, 0.5), 2: np.full(50, 0.7), 3: np.full(5, 2.0)}, n=4000)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(2.0)


def test_h2_plan():
    t1, t2 = run_plan.plan_h2_trials(1), run_plan.plan_h2_trials(2)
    assert len(t1) == 38 and t1 == run_plan.plan_h2_trials(1) and t1 != t2
    levels = list(dict.fromkeys(x[0] for x in t1))
    assert sorted(levels) == ["L0", "L1", "L2", "L3"]
    for lv in levels:
        block = [x for x in t1 if x[0] == lv]
        assert block[0][2] == "char"
        assert sum(x[2] == "chirp" for x in block) == 2 and sum(x[2] == "char_a25_v45_c5" for x in block) == 2
        assert sum(x[2].startswith("replay-") for x in block) == (0 if lv == "L0" else 6)


def test_replay_profiles_follow_the_rule_from_their_sources(tmp_path):
    src = os.path.join(REPLAY_DIR, "source")
    for line in open(os.path.join(src, "sources_sha256.txt")):
        h, name = line.split()
        assert hashlib.sha256(open(os.path.join(src, name), "rb").read()).hexdigest() == h
    written = replay.build(src, str(tmp_path))
    assert len(written) == 6
    for p in written:
        assert filecmp.cmp(p, os.path.join(REPLAY_DIR, os.path.basename(p)), shallow=False)
        a = json.load(open(p[:-4] + ".json"))
        b = json.load(open(os.path.join(REPLAY_DIR, os.path.basename(p)[:-4] + ".json")))
        assert a == b and a["episode_success"] in (0, 1) and a["backlash_rad"] == pytest.approx(1e-4)
