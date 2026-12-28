"""v0.3 online monitor and randomized intervention (sim/monitor_intervention.py).

The fake env from test_physics_rate_coupling.py mirrors robosuite's control loop. Torques depend
on the action so the logged statistics are not trivial.
"""
import csv
import json

import numpy as np
import pytest

from degradation_injection import TransmissionEnvWrapper
from monitor_intervention import (GENERIC, STATE, MonitorModel, MonitoredTransmissionEnvWrapper,
                                  prefix_features, wrap_from_env)
from test_physics_rate_coupling import N_J, FakeMujocoEnv, GymLike


def _torque(k, action):
    return 4.0 * action[:N_J] + 0.5 * np.sin(0.3 * k)


def _action(t):
    return np.array([np.sin(0.2 * t), np.cos(0.15 * t), 0.3, 0.0, 0.1 * np.sin(t), 0.0, -1.0])


class RecordingEnv(GymLike):
    """Records the action that reaches the inner env; moves the end effector with the links."""

    def __init__(self):
        super().__init__(FakeMujocoEnv(_torque))
        self.seen = []

    def step(self, action):
        self.seen.append(np.array(action, dtype=float))
        out = super().step(action)
        r = self._inner.robots[0]
        r.controller.ee_pos = np.array([r.q[0], r.q[1], 0.0])
        return out

    def reset(self, **kwargs):
        out = super().reset(**kwargs)
        self._inner.robots[0].controller = type(self._inner.robots[0].controller)()
        self._inner.robots[0].controller.ee_pos = np.zeros(3)
        return out


def _monitor(K, threshold=0.5):
    feats = [f"prefix{K}_{v}" for v in GENERIC + STATE]
    rng = np.random.default_rng(3)
    return MonitorModel(feats, mean=rng.normal(size=8) * 0.01, std=np.abs(rng.normal(size=8)) + 0.5,
                        coef=rng.normal(size=8), const=0.2, threshold=threshold, task="test")


def _run(wrapper, env, n_episodes, steps, seed=7):
    for ep in range(n_episodes):
        wrapper.reset(seed=seed if ep == 0 else None)
        for t in range(steps):
            wrapper.step(_action(t))
    wrapper.reset()                       # flushes the last episode


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_online_risk_equals_offline_rescoring_of_logged_prefix_columns(tmp_path):
    K = 50
    log = tmp_path / "diag.csv"
    env = RecordingEnv()
    w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(K), decision_step=K,
                                        diagnostic_log_path=str(log))
    _run(w, env, n_episodes=3, steps=K + 15)
    rows = _rows(log)
    assert len(rows) == 3
    m = _monitor(K)
    for r in rows:
        offline = {"mean_action_magnitude": r[f"prefix{K}_mean_action_magnitude"],
                   "action_total_variation": r[f"prefix{K}_action_total_variation"],
                   "joint_vel_rms": r[f"prefix{K}_joint_vel_rms"],
                   "ee_path_length": r[f"prefix{K}_ee_path_length"],
                   "mean_abs_relative_displacement": r[f"prefix{K}_mean_abs_relative_displacement"],
                   "reversal_rate": r[f"prefix{K}_reversal_rate_phys"],
                   "contact_ratio": r[f"prefix{K}_contact_ratio_phys"],
                   "mean_abs_transmitted_torque": r[f"prefix{K}_mean_abs_transmitted_torque"]}
        offline = {k: float(v) for k, v in offline.items()}
        assert offline["ee_path_length"] > 0 and offline["reversal_rate"] >= 0
        assert r["monitor_decided"] == "True"
        assert float(r["monitor_risk"]) == pytest.approx(float(m.failure_risk(offline)[0]), abs=1e-12)
        assert r["monitor_flag"] == str(float(r["monitor_risk"]) >= m.threshold)


def test_prefix_features_match_base_summary(tmp_path):
    """Same buffer, two code paths: the base wrapper's CSV and prefix_features()."""
    K = 50
    log = tmp_path / "diag.csv"
    env = RecordingEnv()
    w = TransmissionEnvWrapper(env, lambda: 0.1, diagnostic_log_path=str(log))
    w.reset(seed=1)
    for t in range(K + 5):
        w.step(_action(t))
    buf = list(w._episode_diag_buffer)
    w.reset()
    row = _rows(log)[0]
    f = prefix_features(buf[:K])
    for k in GENERIC + ["mean_abs_relative_displacement", "mean_abs_transmitted_torque"]:
        assert f[k] == pytest.approx(float(row[f"prefix{K}_{k}"]), rel=1e-12, abs=1e-15)
    assert f["reversal_rate"] == pytest.approx(float(row[f"prefix{K}_reversal_rate_phys"]), abs=1e-15)
    assert f["contact_ratio"] == pytest.approx(float(row[f"prefix{K}_contact_ratio_phys"]), abs=1e-15)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_treatment_probability_extremes(tmp_path, p):
    log = tmp_path / "diag.csv"
    env = RecordingEnv()
    w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), decision_step=5,
                                        treat_prob=p, diagnostic_log_path=str(log))
    _run(w, env, n_episodes=10, steps=8)
    assert {r["treated"] for r in _rows(log)} == {str(bool(p))}


def test_treatment_is_reproducible_and_drawn_without_the_flag(tmp_path):
    def treated(threshold, name):
        log = tmp_path / name
        env = RecordingEnv()
        w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50, threshold), decision_step=5,
                                            treat_seed=11, diagnostic_log_path=str(log))
        _run(w, env, n_episodes=40, steps=8)
        rows = _rows(log)
        return [r["treated"] for r in rows], [r["monitor_flag"] for r in rows]

    t1, f1 = treated(0.5, "a.csv")
    t2, _ = treated(0.5, "b.csv")
    t3, f3 = treated(-1.0, "c.csv")        # every episode flagged
    assert t1 == t2 == t3                  # same assignment whatever the monitor says
    assert set(f3) == {"True"}
    assert 5 < t1.count("True") < 35


def _robot_actions(w):
    """The action the controller received at each control step (recorded by the adapter)."""
    return [d["action"] for d in w._episode_diag_buffer]


def test_scale_applies_only_after_decision_and_spares_gripper():
    K = 10
    env = RecordingEnv()
    w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), decision_step=K,
                                        treat_prob=1.0, intervention="scale", intervention_param=0.5)
    w.reset(seed=0)
    for t in range(K + 5):
        w.step(_action(t))
    for t, a in enumerate(_robot_actions(w)):
        expect = _action(t)
        if t >= K:
            expect[:6] *= 0.5
        np.testing.assert_allclose(a, expect)
    for t, a in enumerate(env.seen):           # the env-facing action is never modified
        np.testing.assert_allclose(a, _action(t))


def test_untreated_episodes_are_untouched():
    env = RecordingEnv()
    w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), decision_step=5,
                                        treat_prob=0.0, intervention="scale", intervention_param=0.5)
    w.reset(seed=0)
    for t in range(20):
        w.step(_action(t))
    for t, a in enumerate(_robot_actions(w)):
        np.testing.assert_allclose(a, _action(t))


def test_smooth_is_a_low_pass_started_from_the_last_raw_action():
    K, beta = 6, 0.7
    env = RecordingEnv()
    w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), decision_step=K,
                                        treat_prob=1.0, intervention="smooth", intervention_param=beta)
    w.reset(seed=0)
    for t in range(K + 4):
        w.step(_action(t))
    acts = _robot_actions(w)
    y = _action(K - 1)[:6]
    for t in range(K, K + 4):
        y = beta * y + (1 - beta) * _action(t)[:6]
        np.testing.assert_allclose(acts[t][:6], y)
        assert acts[t][6] == _action(t)[6]


class DictActionEnv(RecordingEnv):
    """Like GR00T's LIBERO env: takes a dict and hands the controller a flat array."""

    def step(self, action):
        assert isinstance(action, dict)
        return super().step(action["action"])


@pytest.mark.parametrize("intervention,param", [("scale", 0.5), ("smooth", 0.7)])
def test_dict_actions_pass_through_and_the_controller_input_is_changed(tmp_path, intervention, param):
    K = 8
    log = tmp_path / "d.csv"
    env = DictActionEnv()
    w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), decision_step=K,
                                        treat_prob=1.0, intervention=intervention, intervention_param=param,
                                        diagnostic_log_path=str(log))
    w.reset(seed=0)
    for t in range(K + 6):
        w.step({"action": _action(t)})
    acts = _robot_actions(w)
    np.testing.assert_allclose(acts[K - 1], _action(K - 1))
    assert not np.allclose(acts[K + 3][:6], _action(K + 3)[:6])
    np.testing.assert_allclose([a[6] for a in acts], [_action(t)[6] for t in range(K + 6)])
    w.reset()
    r = _rows(log)[0]
    assert (r["treated"], r["intervention"]) == ("True", intervention)


def test_physics_substeps_get_the_same_intervened_action():
    """robosuite calls control() 25 times per env.step(); smoothing must advance once per env.step()."""
    K, beta, n_after = 4, 0.7, 3
    env = RecordingEnv()
    w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), decision_step=K,
                                        treat_prob=1.0, intervention="smooth", intervention_param=beta)
    w.reset(seed=0)
    robot = env._inner.robots[0]
    seen, torque = [], robot.torque_fn

    def spy(k, action):                      # innermost: what the robot itself is commanded
        seen.append(np.array(action, dtype=float))
        return torque(k, action)

    robot.torque_fn = spy
    for t in range(K + n_after):
        w.step(_action(t))
    per_step = 25
    assert len(seen) == per_step * (K + n_after)
    y = _action(K - 1)[:6]
    for t in range(K + n_after):
        block = seen[t * per_step:(t + 1) * per_step]
        assert all(np.allclose(a, block[0]) for a in block)
        if t >= K:
            y = beta * y + (1 - beta) * _action(t)[:6]
            np.testing.assert_allclose(block[0][:6], y)
        else:
            np.testing.assert_allclose(block[0], _action(t))


def test_episode_shorter_than_decision_step_is_logged_undecided(tmp_path):
    log = tmp_path / "diag.csv"
    env = RecordingEnv()
    w = MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), decision_step=50,
                                        diagnostic_log_path=str(log))
    _run(w, env, n_episodes=1, steps=20)
    r = _rows(log)[0]
    assert r["monitor_decided"] == "False" and r["monitor_risk"] == "" and r["treated"] == ""


def test_bad_settings_are_rejected():
    env = RecordingEnv()
    with pytest.raises(ValueError):
        MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), intervention="faster")
    with pytest.raises(ValueError):
        MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50), intervention="scale",
                                        intervention_param=1.5)
    with pytest.raises(ValueError):
        MonitoredTransmissionEnvWrapper(env, lambda: 0.05, monitor=_monitor(50, threshold=None))


def test_wrap_from_env(tmp_path, monkeypatch):
    spec = {"task": "t", "models": {"M_GS": {"features": [f"prefix200_{v}" for v in GENERIC + STATE],
                                             "mean": [0] * 8, "std": [1] * 8, "coef": [0.1] * 8, "const": 0.0},
                                    "M_G": {"features": [f"prefix200_{v}" for v in GENERIC],
                                            "mean": [0] * 4, "std": [1] * 4, "coef": [0.2] * 4, "const": 0.0}},
            "online": {"model": "M_GS", "flag_rate": 0.2, "risk_threshold": 0.4,
                       "risk_threshold_by_model": {"M_GS": 0.4, "M_G": 0.35}}}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(spec))
    monkeypatch.setenv("LIBERO_JOINT_TRANSMISSION", "1")
    monkeypatch.setenv("LIBERO_BACKLASH_RAD", "0.2")
    monkeypatch.delenv("LIBERO_MONITOR_JSON", raising=False)
    plain = wrap_from_env(RecordingEnv())
    assert type(plain) is TransmissionEnvWrapper and plain.backlash_rad_fn() == 0.2

    monkeypatch.setenv("LIBERO_MONITOR_JSON", str(path))
    monkeypatch.setenv("LIBERO_INTERVENTION", "smooth")
    monkeypatch.setenv("LIBERO_INTERVENTION_PARAM", "0.6")
    w = wrap_from_env(RecordingEnv())
    assert isinstance(w, MonitoredTransmissionEnvWrapper)
    assert (w.intervention, w.intervention_param, w.decision_step) == ("smooth", 0.6, 200)
    assert (w.monitor.name, w.monitor.threshold, len(w.monitor.features)) == ("M_G", 0.35, 4)   # default: motion only
    monkeypatch.setenv("LIBERO_MONITOR_MODEL", "M_GS")
    w = wrap_from_env(RecordingEnv())
    assert (w.monitor.name, w.monitor.threshold, len(w.monitor.features)) == ("M_GS", 0.4, 8)
    monkeypatch.delenv("LIBERO_MONITOR_MODEL")

    monkeypatch.setenv("LIBERO_JOINT_TRANSMISSION", "0")
    e = RecordingEnv()
    assert wrap_from_env(e) is e


def test_drop_in_replacement_keeps_v02_arguments(tmp_path, monkeypatch):
    """rollout_policy_v03.py calls this with the v0.2 block's arguments under the old name."""
    from monitor_intervention import transmission_wrapper_from_env as TEW
    spec = {"task": "t", "models": {"M_G": {"features": [f"prefix200_{v}" for v in GENERIC],
                                            "mean": [0] * 4, "std": [1] * 4, "coef": [0.2] * 4, "const": 0.0}},
            "online": {"model": "M_GS", "risk_threshold_by_model": {"M_G": 0.35}}}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(spec))
    args = dict(backlash_rad_fn=lambda: 0.3, diagnostic_log_path=str(tmp_path / "d.csv"),
                extra_log_fields={"n_action_steps": 8}, trajectory_save_dir=None, trajectory_save_prefix="ep")

    monkeypatch.delenv("LIBERO_MONITOR_JSON", raising=False)
    plain = TEW(RecordingEnv(), **args)
    assert type(plain) is TransmissionEnvWrapper
    assert plain.extra_log_fields == {"n_action_steps": 8} and plain.backlash_rad_fn() == 0.3

    monkeypatch.setenv("LIBERO_MONITOR_JSON", str(path))
    monkeypatch.setenv("LIBERO_INTERVENTION", "scale")
    monkeypatch.setenv("LIBERO_INTERVENTION_PARAM", "0.5")
    w = TEW(RecordingEnv(), **args)
    assert isinstance(w, MonitoredTransmissionEnvWrapper)
    assert w.extra_log_fields["n_action_steps"] == 8 and "monitor_model" in w.extra_log_fields
    assert (w.monitor.name, w.intervention, w.intervention_param, w.backlash_rad_fn()) == ("M_G", "scale", 0.5, 0.3)
