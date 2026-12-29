"""H2 policy replay profiles (hardware/scripts/replay.py) and the profiles they join."""
import hashlib
import json
import os

import numpy as np
import pytest

import profiles
import replay


def _fp(p):
    return hashlib.sha256(p.t.tobytes() + p.x.tobytes()).hexdigest()[:16]


@pytest.mark.parametrize("spec,fp", [("char", "13325f60f97592cc"), ("h3:K=4,speed=15", "f7f771faae5bc089"),
                                     ("h3:K=16,speed=45", "38fc2411d7ebbcf1"), ("h3:K=48,speed=15", "3ae202a76be50dd7"),
                                     ("linearity", "11da13b69db722b3"), ("chirp", "362e32135bf67eae")])
def test_h1_h3_profiles_are_unchanged(spec, fp):
    assert _fp(profiles.from_spec(spec)) == fp          # fingerprints taken before replay was added


def test_reversals_count_moves_of_at_least_the_hysteresis():
    x = [0, 1, 2, 1.6, 2.2, 1.0, 0.4, 0.8, 0.5, 1.5]      # wiggles under 0.5 deg do not count
    pts, first = replay.turning_points(np.array(x, float))
    assert first == 1 and [x[i] for i in pts] == [2.2, 0.4]
    assert replay.count_reversals(np.zeros(10)) == 0


def test_joint_with_most_reversals_ties_to_the_lower_index():
    t = np.arange(200) * 0.05
    m = np.column_stack([np.sin(t) * 5, np.sin(3 * t) * 5, np.sin(3 * t) * 5, np.zeros_like(t)])
    j, counts = replay.select_joint(m)
    assert j == 1 and counts[1] == counts[2] > counts[0] > counts[3] == 0


def test_trace_starts_at_zero_goes_positive_first_and_adds_no_extrema():
    t = np.arange(100) * 0.05
    x = 30 - 10 * np.sin(1.5 * t)                       # starts at 30, first moves down
    tt, y, meta = replay.make_trace(x)
    assert y[0] == 0 and meta["sign"] == -1 and meta["scale"] == 1.0
    assert y[np.argmax(np.abs(y) > 0.5)] > 0
    assert meta["reversals"] == meta["reversals_src"] == replay.count_reversals(10 * np.sin(1.5 * t))
    assert np.allclose(np.diff(tt), 0.001) and tt[-1] == pytest.approx(99 * 0.05)


def test_fast_or_large_traces_are_scaled_by_one_factor():
    t = np.arange(200) * 0.05
    tt, y, meta = replay.make_trace(200 * np.sin(2 * t))   # 200 deg and 400 deg/s
    assert meta["scale"] < 1
    assert meta["peak_deg"] <= replay.MAX_DEG + 1e-9 and meta["peak_deg_s"] <= replay.MAX_DEG_S + 1e-6
    assert meta["reversals"] == replay.count_reversals(y)


def _episode(path, motor_rad, success=1, b=1e-4):
    link = motor_rad - 1e-5
    np.savez(path, link_pos=link, relative_displacement=motor_rad - link, transmitted_torque=np.zeros_like(link),
             contact_state=np.zeros(link.shape, np.int8), backlash_rad=np.asarray(b), true_success=np.asarray(success))


def test_build_uses_the_first_episode_and_writes_loadable_profiles(tmp_path):
    t = np.arange(300) * 0.05
    for policy in ("gr00t", "pi05"):
        for task in ("scene3", "scene4"):
            m = np.column_stack([0.1 * np.sin(t)] + [0.1 * np.sin((2 + k) * t) if k == 3 else 0.02 * np.sin(t) for k in range(6)])
            _episode(tmp_path / f"{policy}_{task}_ab12_0000.npz", m, success=0)
            _episode(tmp_path / f"{policy}_{task}_ab12_0001.npz", np.zeros_like(m))   # later episodes are ignored
    out = tmp_path / "out"
    written = replay.build(str(tmp_path), str(out))
    assert len(written) == 4
    meta = json.load(open(out / "gr00t_scene3.json"))
    assert meta["joint"] == 5 and meta["episode_success"] == 0 and meta["source"] == "gr00t_scene3_ab12_0000.npz"
    p = profiles.from_spec(f"replay:file={out / 'gr00t_scene3.csv'}")
    assert p.name == "replay-gr00t_scene3" and p.start == 0 and p.reversals() >= meta["reversals"]
    assert p.duration == pytest.approx(299 * 0.05, abs=1e-3)


def test_build_refuses_episodes_from_several_environments(tmp_path):
    m = np.zeros((20, 7))
    _episode(tmp_path / "gr00t_scene3_aa_0000.npz", m)
    _episode(tmp_path / "gr00t_scene3_bb_0000.npz", m)
    with pytest.raises(ValueError):
        replay.build(str(tmp_path), str(tmp_path / "out"))
    with pytest.raises(ValueError):
        profiles.from_spec("replay:path=x.csv")
