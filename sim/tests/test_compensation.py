"""v0.3c backlash compensation (sim/compensation.py)."""
import csv
import json

import numpy as np
import pytest

from compensation import (CompensatedTransmissionAdapter, CompensatedTransmissionEnvWrapper,
                          CompensationConfig)
from degradation_injection import ContactState, JointTorqueTransmissionAdapter, TransmissionEnvWrapper
from test_physics_rate_coupling import N_J, FakeMujocoEnv, GymLike

DT, SUB = 0.002, 25


def _drive(adapter, b, steps=400, seed=0, link=None):
    """Random torque sequence with reversals; the link follows a simple damped integrator."""
    rng = np.random.default_rng(seed)
    n = adapter.n_joints
    q, qd = np.zeros(n), np.zeros(n)
    adapter.reset(link_pos=q)
    out = []
    for k in range(steps):
        tau_cmd = 20 * np.sin(0.05 * k + np.arange(n)) + rng.normal(0, 2, n)
        tau, diag = adapter.step(tau_cmd, q, qd, b, DT, SUB)
        qd = qd + (tau - 2.0 * qd) / 0.5 * DT
        q = q + qd * DT
        out.append((tau.copy(), diag["motor_pos"].copy(), diag["contact_state"].copy()))
    return out


def _same(a, b):
    return all(np.array_equal(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


@pytest.mark.parametrize("b", [1e-4, 0.05, 0.3, 0.5])
def test_off_is_bit_for_bit_the_v02_adapter(b):
    base = _drive(JointTorqueTransmissionAdapter(3), b)
    assert _same(base, _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig(mode="none")), b))
    zero = CompensationConfig(mode="gap_pd", stiffness=0.0, damping=0.0)
    assert _same(base, _drive(CompensatedTransmissionAdapter(3, compensation=zero), b))


def test_zero_backlash_bypass_is_unchanged():
    base = _drive(JointTorqueTransmissionAdapter(3), 0.0)
    assert _same(base, _drive(CompensatedTransmissionAdapter(3, compensation=CompensationConfig()), 0.0))


def _crossing_time(adapter, b, tau=10.0):
    """Start pressed on the negative flank, command +tau with the link held still; time to contact."""
    q = np.zeros(1)
    adapter.reset(link_pos=q)
    adapter.motor_pos = q - b / 2 - 1e-4
    adapter.contact_state[:] = ContactState.NEGATIVE_CONTACT
    for k in range(2000):
        _, diag = adapter.step(np.array([tau]), q, np.zeros(1), b, DT, SUB)
        if diag["contact_state"][0] == ContactState.POSITIVE_CONTACT:
            return (k + 1) * DT
    return np.inf


@pytest.mark.parametrize("b", [0.1, 0.3, 0.5])
def test_compensation_crosses_the_gap_faster(b):
    """Small commands cross slowly without help (0.43-1.45 s at 2 Nm); that is where it matters.
    Large commands cross quickly anyway, and compensation must not slow them down."""
    off = _crossing_time(JointTorqueTransmissionAdapter(1), b, tau=2.0)
    on = _crossing_time(CompensatedTransmissionAdapter(1, compensation=CompensationConfig()), b, tau=2.0)
    assert on < 0.5 * off, (on, off)
    off = _crossing_time(JointTorqueTransmissionAdapter(1), b, tau=10.0)
    on = _crossing_time(CompensatedTransmissionAdapter(1, compensation=CompensationConfig()), b, tau=10.0)
    assert on <= off, (on, off)


def test_no_compensation_in_contact_or_inside_the_deadband():
    cfg = CompensationConfig()
    a = CompensatedTransmissionAdapter(1, compensation=cfg)
    q = np.zeros(1)
    a.reset(link_pos=q)
    a.motor_pos = q + 0.15 + 1e-3                   # pressed on the positive flank (b = 0.3)
    _, diag = a.step(np.array([5.0]), q, np.zeros(1), 0.3, DT, SUB)
    assert diag["contact_state"][0] == ContactState.POSITIVE_CONTACT and diag["comp_torque"][0] == 0.0

    a.reset(link_pos=q)                              # in the gap, command below the deadband
    _, diag = a.step(np.array([0.5 * cfg.torque_deadband]), q, np.zeros(1), 0.3, DT, SUB)
    assert diag["comp_torque"][0] == 0.0 and diag["comp_active_frac"] == 0.0


def test_added_torque_is_capped():
    cfg = CompensationConfig(stiffness=1e6, damping=0.0, max_torque=7.0)
    a = CompensatedTransmissionAdapter(1, compensation=cfg)
    q = np.zeros(1)
    a.reset(link_pos=q)
    _, diag = a.step(np.array([5.0]), q, np.zeros(1), 0.5, DT, 1)
    assert abs(diag["comp_torque"][0]) == pytest.approx(7.0)


def test_sign_symmetry():
    def run(sign):
        a = CompensatedTransmissionAdapter(2, compensation=CompensationConfig())
        q = np.zeros(2)
        a.reset(link_pos=q)
        res = []
        for k in range(200):
            tau, d = a.step(sign * np.array([8 * np.sin(0.1 * k), 3.0]), q, np.zeros(2), 0.2, DT, SUB)
            res.append((tau, d["motor_pos"]))
        return res
    for (tp, mp), (tn, mn) in zip(run(1.0), run(-1.0)):
        np.testing.assert_allclose(tp, -tn, atol=1e-9)
        np.testing.assert_allclose(mp, -mn, atol=1e-12)


def _torque(k, action):
    return 6.0 * np.sin(0.3 * k + np.arange(N_J)) * (1 + action[:N_J])


def test_wrapper_logs_compensation_and_uses_the_compensated_adapter(tmp_path):
    log = tmp_path / "d.csv"
    w = CompensatedTransmissionEnvWrapper(GymLike(FakeMujocoEnv(_torque)), lambda: 0.3,
                                          compensation=CompensationConfig(), diagnostic_log_path=str(log))
    for ep in range(2):
        w.reset(seed=1 if ep == 0 else None)
        assert isinstance(w.adapter, CompensatedTransmissionAdapter)
        for t in range(30):
            w.step(np.array([0.1 * np.sin(t), 0.2, 0, 0, 0, 0, -1.0]))
    w.reset()
    rows = list(csv.DictReader(open(log)))
    assert len(rows) == 2
    for r in rows:
        assert r["compensation"] == "gap_pd" and float(r["comp_stiffness"]) == 1e3
        assert float(r["comp_active_frac"]) > 0 and float(r["comp_mean_abs_torque"]) > 0
        assert float(r["adapter_time_per_step"]) == pytest.approx(0.05)


def test_factory(monkeypatch, tmp_path):
    from monitor_intervention import transmission_wrapper_from_env as TEW
    args = dict(backlash_rad_fn=lambda: 0.2, diagnostic_log_path=None, extra_log_fields={"n_action_steps": 8})
    for k in ("LIBERO_MONITOR_JSON", "LIBERO_COMPENSATION", "LIBERO_COMP_STIFFNESS"):
        monkeypatch.delenv(k, raising=False)
    assert type(TEW(GymLike(FakeMujocoEnv(_torque)), **args)) is TransmissionEnvWrapper

    monkeypatch.setenv("LIBERO_COMPENSATION", "gap_pd")
    w = TEW(GymLike(FakeMujocoEnv(_torque)), **args)
    assert isinstance(w, CompensatedTransmissionEnvWrapper) and w.compensation.stiffness == 1e3
    assert w.extra_log_fields["n_action_steps"] == 8
    monkeypatch.setenv("LIBERO_COMP_STIFFNESS", "500")
    assert TEW(GymLike(FakeMujocoEnv(_torque)), **args).compensation.stiffness == 500.0

    monkeypatch.setenv("LIBERO_COMPENSATION", "none")
    assert TEW(GymLike(FakeMujocoEnv(_torque)), **args).compensation.mode == "none"

    monkeypatch.setenv("LIBERO_COMPENSATION", "bogus")
    with pytest.raises(ValueError):
        TEW(GymLike(FakeMujocoEnv(_torque)), **args)

    spec = tmp_path / "m.json"
    spec.write_text(json.dumps({"models": {}}))
    monkeypatch.setenv("LIBERO_COMPENSATION", "gap_pd")
    monkeypatch.setenv("LIBERO_MONITOR_JSON", str(spec))
    with pytest.raises(ValueError):
        TEW(GymLike(FakeMujocoEnv(_torque)), **args)


def test_backlash_scale_changes_the_target_not_the_contact():
    b, q = 0.4, np.zeros(1)
    out = {}
    for scale in (0.7, 1.0, 1.3):
        cfg = CompensationConfig(damping=0.0, max_torque=1e9, backlash_scale=scale)
        a = CompensatedTransmissionAdapter(1, compensation=cfg)
        a.reset(link_pos=q)
        _, d = a.step(np.array([5.0]), q, np.zeros(1), b, DT, 1)
        out[scale] = d["comp_torque"][0]
        assert out[scale] == pytest.approx(cfg.stiffness * scale * b / 2)
        a.reset(link_pos=q)
        a.motor_pos = q + 0.9 * b / 2                # inside the true gap whatever b is assumed
        _, d = a.step(np.array([5.0]), q, np.zeros(1), b, DT, 1)
        assert d["contact_state"][0] == ContactState.FREE
    with pytest.raises(ValueError):
        CompensationConfig(backlash_scale=0.0)


def test_backlash_scale_from_env(monkeypatch):
    from monitor_intervention import transmission_wrapper_from_env as TEW
    monkeypatch.delenv("LIBERO_MONITOR_JSON", raising=False)
    monkeypatch.setenv("LIBERO_COMPENSATION", "gap_pd")
    monkeypatch.setenv("LIBERO_COMP_BACKLASH_SCALE", "0.7")
    w = TEW(GymLike(FakeMujocoEnv(_torque)), lambda: 0.2)
    assert w.compensation.backlash_scale == 0.7


@pytest.mark.parametrize("scale", [0.7, 1.3])
@pytest.mark.parametrize("b", [0.2, 0.5])
def test_wrong_backlash_estimate_does_not_trap_the_motor_in_the_gap(b, scale):
    off = _crossing_time(JointTorqueTransmissionAdapter(1), b, tau=2.0)
    cfg = CompensationConfig(backlash_scale=scale)
    on = _crossing_time(CompensatedTransmissionAdapter(1, compensation=cfg), b, tau=2.0)
    assert on < off, (on, off)
