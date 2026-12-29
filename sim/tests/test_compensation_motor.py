"""v0.6: compensation with no link-side encoder (sim/compensation_motor.py)."""
import csv

import numpy as np
import pytest

from compensation import CompensatedTransmissionAdapter, CompensatedTransmissionEnvWrapper, CompensationConfig
from compensation_motor import (PRESETS, replace, MotorOnlyCompensatedAdapter, MotorOnlyCompensatedEnvWrapper,
                                MotorSensingConfig, calibrate, identify_backlash, identify_motor,
                                transmission_wrapper_from_env)
from compensation_sensing import SensedCompensatedEnvWrapper
from degradation_injection import ContactState, TransmissionEnvWrapper
from test_compensation import DT, SUB, _drive, _same, _torque
from test_physics_rate_coupling import FakeMujocoEnv, GymLike

EXACT = MotorSensingConfig(name="exact", delay=0.0, motor_res=0.0, torque_noise=0.0)


def test_motor_bench_identification():
    m = identify_motor(EXACT, 3, rng=np.random.default_rng(0))
    np.testing.assert_allclose(m["inertia"], 1.0, rtol=0.01)
    np.testing.assert_allclose(m["damping"], 5.0, rtol=0.02)
    g = identify_motor(PRESETS["good"], 3, rng=np.random.default_rng(0))   # torque gain error +5% scales both
    np.testing.assert_allclose(g["inertia"], 1.05, rtol=0.03)
    np.testing.assert_allclose(g["damping"], 5.25, rtol=0.1)


@pytest.mark.parametrize("sense", [EXACT, PRESETS["good"], PRESETS["poor"]], ids=["exact", "good", "poor"])
@pytest.mark.parametrize("b", [0.05, 0.3])
def test_backlash_identification_with_the_output_locked(sense, b):
    m = identify_motor(sense, 3, rng=np.random.default_rng(0))
    b_hat = identify_backlash(b, sense, 3, rng=np.random.default_rng(1), motor=m)
    np.testing.assert_allclose(b_hat, b, rtol=0.015)


def test_calibration_is_one_per_robot():
    a, b = calibrate(0.1, PRESETS["good"], 2), calibrate(0.1, PRESETS["good"], 2)
    for k in ("b_hat", "inertia", "damping"):
        np.testing.assert_array_equal(a[k], b[k])
    a["b_hat"][:] = 0                                    # callers get copies
    assert calibrate(0.1, PRESETS["good"], 2)["b_hat"][0] > 0


@pytest.mark.parametrize("b", [1e-4, 0.01])
def test_gaps_below_b_min_are_left_alone_bit_for_bit(b):
    model = calibrate(b, PRESETS["good"], 3)
    assert np.all(np.nan_to_num(model["b_hat"]) < PRESETS["good"].b_min)
    off = _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig(mode="none")), b, steps=600)
    motor = _drive(MotorOnlyCompensatedAdapter(3, compensation=CompensationConfig(), sensing=PRESETS["good"],
                                               model=model, rng=np.random.default_rng(0)), b, steps=600)
    assert _same(off, motor)


def test_off_mode_and_zero_backlash_are_untouched():
    model = calibrate(0.3, PRESETS["good"], 3)
    for b in (0.0, 0.3):
        off = _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig(mode="none")), b)
        assert _same(off, _drive(MotorOnlyCompensatedAdapter(3, compensation=CompensationConfig(mode="none"),
                                                             sensing=PRESETS["good"], model=model), b))
    base = _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig()), 0.0)
    assert _same(base, _drive(MotorOnlyCompensatedAdapter(3, compensation=CompensationConfig(), sensing=PRESETS["good"],
                                                          model=model), 0.0))


def _anchored_crossing_time(adapter, b, tau=2.0):
    """Link held still. Press the motor onto the negative flank (-5 Nm for 50 ms, long enough for a
    motor-side estimate to find it), then command +tau: time until positive contact."""
    q = np.zeros(1)
    adapter.reset(link_pos=q)
    for _ in range(25):
        adapter.step(np.array([-5.0]), q, np.zeros(1), b, DT, SUB)
    for k in range(3000):
        _, diag = adapter.step(np.array([tau]), q, np.zeros(1), b, DT, SUB)
        if diag["contact_state"][0] == ContactState.POSITIVE_CONTACT:
            return (k + 1) * DT
    return np.inf


@pytest.mark.parametrize("preset", ["good", "poor"])
@pytest.mark.parametrize("b", [0.2, 0.5])
def test_motor_only_compensation_crosses_the_gap_faster(preset, b):
    """Faster than the command alone; much faster without the guard. With guard 0.2 the command
    closes the last 20% of the gap by itself, which at 2 Nm takes most of the time."""
    def crossing(sense):
        return _anchored_crossing_time(MotorOnlyCompensatedAdapter(1, compensation=CompensationConfig(), sensing=sense,
                                                                   model=calibrate(b, sense, 1),
                                                                   rng=np.random.default_rng(1)), b)
    off = _anchored_crossing_time(CompensatedTransmissionAdapter(1, compensation=CompensationConfig(mode="none")), b)
    on = crossing(PRESETS[preset])
    unguarded = crossing(replace(PRESETS[preset], guard=0.0))
    assert on < 0.85 * off, (on, off)
    assert unguarded < 0.5 * off, (unguarded, off)


def test_detected_contact_switches_the_compensator_off():
    b = 0.3
    a = MotorOnlyCompensatedAdapter(1, compensation=CompensationConfig(), sensing=PRESETS["good"],
                                    model=calibrate(b, PRESETS["good"], 1), rng=np.random.default_rng(2))
    q = np.zeros(1)
    a.reset(link_pos=q)
    torques = []
    for _ in range(200):                                 # 0.4 s pushing +20 Nm against a link held still (contact at ~0.17 s)
        _, d = a.step(np.array([20.0]), q, np.zeros(1), b, DT, SUB)
        torques.append(d["comp_torque"][0])
    assert d["contact_state"][0] == ContactState.POSITIVE_CONTACT
    assert max(torques) > 0                              # it helped cross
    assert torques[-50:] == [0.0] * 50                   # and stays off in contact


def test_noise_is_reproducible_and_the_global_rng_untouched():
    def run(seed):
        np.random.seed(seed)
        w = MotorOnlyCompensatedEnvWrapper(GymLike(FakeMujocoEnv(_torque)), lambda: 0.3,
                                           compensation=CompensationConfig(), sensing=PRESETS["poor"])
        w.reset(seed=1)
        for t in range(10):
            w.step(np.array([0.1 * np.sin(t), 0.2, 0, 0, 0, 0, -1.0]))
        return w.adapter.motor_pos.copy()
    np.testing.assert_array_equal(run(3), run(3))
    assert not np.array_equal(run(3), run(4))
    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    w = MotorOnlyCompensatedEnvWrapper(GymLike(FakeMujocoEnv(_torque)), lambda: 0.3,
                                       compensation=CompensationConfig(), sensing=PRESETS["poor"])
    w.reset(seed=1)
    np.testing.assert_array_equal(np.random.get_state()[1], before)


def test_wrapper_calibrates_once_and_logs(tmp_path):
    log = tmp_path / "d.csv"
    w = MotorOnlyCompensatedEnvWrapper(GymLike(FakeMujocoEnv(_torque)), lambda: 0.3, compensation=CompensationConfig(),
                                       sensing=PRESETS["good"], diagnostic_log_path=str(log),
                                       extra_log_fields={"n_action_steps": 8})
    for ep in range(2):
        w.reset(seed=1 if ep == 0 else None)
        assert isinstance(w.adapter, MotorOnlyCompensatedAdapter)
        model = w.model
        for t in range(30):
            w.step(np.array([0.1 * np.sin(t), 0.2, 0, 0, 0, 0, -1.0]))
    w.reset()
    assert w.model is model
    rows = list(csv.DictReader(open(log)))
    assert len(rows) == 2
    r = rows[0]
    assert (r["compensation"], r["comp_motor"], r["n_action_steps"]) == ("gap_pd", "good", "8")
    assert float(r["comp_b_hat"]) == pytest.approx(0.3, rel=0.01)
    assert float(r["comp_motor_guard"]) == 0.2 and float(r["comp_active_frac"]) > 0
    assert float(r["adapter_time_per_step"]) == pytest.approx(0.05)


def test_factory(monkeypatch):
    for k in ("LIBERO_MONITOR_JSON", "LIBERO_COMP_SENSING", "LIBERO_COMP_MOTOR", "LIBERO_COMPENSATION"):
        monkeypatch.delenv(k, raising=False)
    env = lambda: GymLike(FakeMujocoEnv(_torque))   # noqa: E731
    assert type(transmission_wrapper_from_env(env(), lambda: 0.2)) is TransmissionEnvWrapper
    monkeypatch.setenv("LIBERO_COMPENSATION", "gap_pd")
    assert type(transmission_wrapper_from_env(env(), lambda: 0.2)) is CompensatedTransmissionEnvWrapper
    monkeypatch.setenv("LIBERO_COMP_SENSING", "good")
    assert type(transmission_wrapper_from_env(env(), lambda: 0.2)) is SensedCompensatedEnvWrapper
    monkeypatch.setenv("LIBERO_COMP_MOTOR", "good")
    with pytest.raises(ValueError):                  # one sensing setting at a time
        transmission_wrapper_from_env(env(), lambda: 0.2)
    monkeypatch.delenv("LIBERO_COMP_SENSING")
    w = transmission_wrapper_from_env(env(), lambda: 0.2, extra_log_fields={"n_action_steps": 5})
    assert isinstance(w, MotorOnlyCompensatedEnvWrapper) and w.sensing == PRESETS["good"]
    assert w.extra_log_fields["n_action_steps"] == 5
    monkeypatch.setenv("LIBERO_COMP_MOTOR", "great")
    with pytest.raises(ValueError):
        transmission_wrapper_from_env(env(), lambda: 0.2)
    monkeypatch.setenv("LIBERO_COMP_MOTOR", "poor")
    monkeypatch.setenv("LIBERO_COMPENSATION", "none")
    with pytest.raises(ValueError):
        transmission_wrapper_from_env(env(), lambda: 0.2)


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        MotorSensingConfig(link_model="drift")
    with pytest.raises(ValueError):
        MotorSensingConfig(contact_confirm=0)
    with pytest.raises(ValueError):
        MotorSensingConfig(torque_gain_err=-1.0)
    with pytest.raises(RuntimeError):
        a = MotorOnlyCompensatedAdapter(1, compensation=CompensationConfig(), sensing=PRESETS["good"])
        a.reset(link_pos=np.zeros(1))
        a.step(np.array([1.0]), np.zeros(1), np.zeros(1), 0.3, DT, SUB)
