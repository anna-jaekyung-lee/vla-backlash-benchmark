"""v0.5 step 1: the compensator with realistic sensing (sim/compensation_sensing.py)."""
import csv

import numpy as np
import pytest

from compensation import CompensatedTransmissionAdapter, CompensatedTransmissionEnvWrapper, CompensationConfig
from compensation_sensing import (PRESETS, SensedCompensatedAdapter, SensedCompensatedEnvWrapper, SensingConfig,
                                  compensation_from_env, transmission_wrapper_from_env)
from degradation_injection import TransmissionEnvWrapper
from test_compensation import _crossing_time, _drive, _same, _torque
from test_physics_rate_coupling import FakeMujocoEnv, GymLike

PERFECT = SensingConfig(name="perfect", period=None, delay=0.0, link_res=0.0, motor_res=0.0,
                        link_noise=0.0, velocity="true")


@pytest.mark.parametrize("b", [1e-4, 0.1, 0.3, 0.5])
def test_perfect_sensing_is_bit_for_bit_the_v03c_compensator(b):
    ideal = _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig()), b, steps=600)
    sensed = _drive(SensedCompensatedAdapter(3, compensation=CompensationConfig(), sensing=PERFECT), b, steps=600)
    assert _same(ideal, sensed)


@pytest.mark.parametrize("preset", ["good", "poor"])
def test_off_and_zero_backlash_are_untouched_by_sensing(preset):
    s = PRESETS[preset]
    for b in (0.0, 0.3):
        off = _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig(mode="none")), b)
        assert _same(off, _drive(SensedCompensatedAdapter(3, compensation=CompensationConfig(mode="none"),
                                                          sensing=s, rng=np.random.default_rng(0)), b))
    base = _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig()), 0.0)
    assert _same(base, _drive(SensedCompensatedAdapter(3, compensation=CompensationConfig(), sensing=s,
                                                       rng=np.random.default_rng(0)), 0.0))


def test_torque_is_held_between_updates_and_uses_delayed_measurements():
    sub = 0.002 / 25
    s = SensingConfig(period=1e-3, delay=2e-3, link_res=0.0, motor_res=0.0, link_noise=0.0, vel_cutoff=100.0)
    a = SensedCompensatedAdapter(1, compensation=CompensationConfig(), sensing=s, rng=np.random.default_rng(0))
    q = np.zeros(1)
    a.reset(link_pos=q)
    calls, motor_seen, torque = [], [], []
    measure = a._measure

    def spy(sub_dt):
        calls.append(len(torque))
        motor_seen.append(a._buf[0][0][0])
        return measure(sub_dt)

    a._measure = spy
    history = []
    for k in range(100):                                 # 8 ms, one substep per call
        history.append(a.motor_pos[0])
        _, d = a.step(np.array([1.5]), q, np.zeros(1), 0.5, sub, 1)
        torque.append(d["comp_torque"][0])
    assert calls == [0, 13, 25, 38, 50, 63, 75, 88] or len(calls) in (8, 9)
    for start, end in zip(calls, calls[1:]):             # held between updates
        assert len(set(torque[start:end])) == 1
    for c, m in zip(calls, motor_seen):                  # the reading is 25 substeps (2 ms) old
        assert m == history[max(c - 25, 0)]


@pytest.mark.parametrize("preset", ["good", "poor"])
@pytest.mark.parametrize("b", [0.2, 0.5])
def test_realistic_sensing_still_crosses_the_gap_faster(preset, b):
    off = _crossing_time(CompensatedTransmissionAdapter(1, compensation=CompensationConfig(mode="none")), b, tau=2.0)
    on = _crossing_time(SensedCompensatedAdapter(1, compensation=CompensationConfig(), sensing=PRESETS[preset],
                                                 rng=np.random.default_rng(1)), b, tau=2.0)
    assert on < 0.7 * off, (on, off)


def test_noise_is_reproducible_from_the_global_seed(tmp_path):
    def run(seed):
        np.random.seed(seed)
        w = SensedCompensatedEnvWrapper(GymLike(FakeMujocoEnv(_torque)), lambda: 0.3,
                                        compensation=CompensationConfig(), sensing=PRESETS["poor"])
        w.reset(seed=1)
        out = [w.step(np.array([0.1 * np.sin(t), 0.2, 0, 0, 0, 0, -1.0])) for t in range(10)]
        return np.array([w.adapter.motor_pos.copy()])
    np.testing.assert_array_equal(run(3), run(3))
    assert not np.array_equal(run(3), run(4))
    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    w = SensedCompensatedEnvWrapper(GymLike(FakeMujocoEnv(_torque)), lambda: 0.3,
                                    compensation=CompensationConfig(), sensing=PRESETS["poor"])
    w.reset(seed=1)
    np.testing.assert_array_equal(np.random.get_state()[1], before)   # global RNG not consumed


def test_wrapper_logs_sensing(tmp_path):
    log = tmp_path / "d.csv"
    w = SensedCompensatedEnvWrapper(GymLike(FakeMujocoEnv(_torque)), lambda: 0.3, compensation=CompensationConfig(),
                                    sensing=PRESETS["good"], diagnostic_log_path=str(log),
                                    extra_log_fields={"n_action_steps": 8})
    w.reset(seed=1)
    assert isinstance(w.adapter, SensedCompensatedAdapter)
    for t in range(30):
        w.step(np.array([0.1 * np.sin(t), 0.2, 0, 0, 0, 0, -1.0]))
    w.reset()
    r = next(csv.DictReader(open(log)))
    assert (r["compensation"], r["comp_sensing"], r["n_action_steps"]) == ("gap_pd", "good", "8")
    assert float(r["comp_sense_delay"]) == 1e-3 and float(r["comp_active_frac"]) > 0
    assert float(r["adapter_time_per_step"]) == pytest.approx(0.05)


def test_factory(monkeypatch):
    for k in ("LIBERO_MONITOR_JSON", "LIBERO_COMP_SENSING", "LIBERO_COMPENSATION", "LIBERO_COMP_BACKLASH_SCALE"):
        monkeypatch.delenv(k, raising=False)
    env = lambda: GymLike(FakeMujocoEnv(_torque))   # noqa: E731
    assert type(transmission_wrapper_from_env(env(), lambda: 0.2)) is TransmissionEnvWrapper
    monkeypatch.setenv("LIBERO_COMPENSATION", "gap_pd")
    monkeypatch.setenv("LIBERO_COMP_BACKLASH_SCALE", "1.3")
    v04 = transmission_wrapper_from_env(env(), lambda: 0.2)
    assert type(v04) is CompensatedTransmissionEnvWrapper
    monkeypatch.setenv("LIBERO_COMP_SENSING", "poor")
    w = transmission_wrapper_from_env(env(), lambda: 0.2, extra_log_fields={"n_action_steps": 5})
    assert isinstance(w, SensedCompensatedEnvWrapper) and w.sensing == PRESETS["poor"]
    assert w.compensation == v04.compensation == compensation_from_env()
    assert w.extra_log_fields["n_action_steps"] == 5
    monkeypatch.setenv("LIBERO_COMP_SENSING", "great")
    with pytest.raises(ValueError):
        transmission_wrapper_from_env(env(), lambda: 0.2)
    monkeypatch.setenv("LIBERO_COMP_SENSING", "good")
    monkeypatch.setenv("LIBERO_COMPENSATION", "none")
    with pytest.raises(ValueError):
        transmission_wrapper_from_env(env(), lambda: 0.2)


@pytest.mark.parametrize("preset", ["good", "poor"])
def test_robust_law_stays_off_when_the_gap_is_below_the_sensors(preset):
    a = SensedCompensatedAdapter(3, compensation=CompensationConfig(), sensing=PRESETS[preset],
                                 rng=np.random.default_rng(0))
    out = _drive(a, 1e-4)
    off = _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig(mode="none")), 1e-4)
    for (t1, m1, c1), (t2, m2, c2) in zip(out, off):
        np.testing.assert_allclose(t1, t2, atol=1e-9)
        np.testing.assert_allclose(m1, m2, atol=1e-12)
    assert a.margin() > 0 and PRESETS[preset].law == "robust"


def test_bad_law_is_rejected():
    with pytest.raises(ValueError):
        SensingConfig(law="magic")
