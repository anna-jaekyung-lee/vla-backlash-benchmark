"""v0.3 monitor inside real robosuite 1.4 (skipped when robosuite is not installed).

Checks that the risk computed online at the decision step equals the risk recomputed offline
from the prefix columns the base wrapper logs, and that the scale intervention reaches the
robot's controller only after the decision step while the env-facing action is left untouched.
"""
import csv

import numpy as np
import pytest

suite = pytest.importorskip("robosuite")

from monitor_intervention import GENERIC, STATE, MonitorModel, MonitoredTransmissionEnvWrapper  # noqa: E402

K = 50


class _Unwrapped:
    def __init__(self, env):
        self._env = env


class RobosuiteGymLike:
    def __init__(self, env):
        self._env = env
        self.unwrapped = _Unwrapped(env)
        self.action_space = self.observation_space = None
        self.seen = []

    def reset(self, **kwargs):
        return self._env.reset()

    def step(self, action):
        self.seen.append(np.array(action, dtype=float))
        return self._env.step(action)


def _action(t):
    w = 2 * np.pi * t / 40.0
    return np.array([0.6 * np.sin(w), 0.6 * np.cos(w), 0.4 * np.sin(2 * w), 0, 0, 0.3 * np.sin(w), -1.0])


def _monitor():
    rng = np.random.default_rng(5)
    return MonitorModel([f"prefix{K}_{v}" for v in GENERIC + STATE], mean=np.zeros(8),
                        std=np.abs(rng.normal(size=8)) + 0.1, coef=rng.normal(size=8), const=0.0,
                        threshold=0.5, task="lift")


def test_online_risk_matches_logged_prefix_columns_in_robosuite(tmp_path):
    env = suite.make("Lift", robots="Panda",
                     controller_configs=suite.load_controller_config(default_controller="OSC_POSE"),
                     has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                     control_freq=20, horizon=10_000, ignore_done=True)
    try:
        gl = RobosuiteGymLike(env)
        log = tmp_path / "diag.csv"
        w = MonitoredTransmissionEnvWrapper(gl, lambda: 0.1, monitor=_monitor(), decision_step=K,
                                            treat_prob=1.0, intervention="scale", intervention_param=0.5,
                                            diagnostic_log_path=str(log))
        np.random.seed(0)
        w.reset()
        for t in range(K + 10):
            w.step(_action(t))
        robot_actions = [d["action"] for d in w._episode_diag_buffer]
        w.reset()
    finally:
        env.close()

    with open(log) as f:
        row = next(csv.DictReader(f))
    offline = {v: float(row[f"prefix{K}_{v}"]) for v in GENERIC + ["mean_abs_relative_displacement",
                                                                   "mean_abs_transmitted_torque"]}
    offline["reversal_rate"] = float(row[f"prefix{K}_reversal_rate_phys"])
    offline["contact_ratio"] = float(row[f"prefix{K}_contact_ratio_phys"])
    assert offline["ee_path_length"] > 0
    assert float(row["monitor_risk"]) == pytest.approx(float(_monitor().failure_risk(offline)[0]), abs=1e-12)
    assert row["treated"] == "True"
    for t, a in enumerate(robot_actions):              # what the controller received
        expect = _action(t)
        if t >= K:
            expect[:6] *= 0.5
        np.testing.assert_allclose(a, expect)
    for t, a in enumerate(gl.seen[: K + 10]):          # the env-facing action is untouched
        np.testing.assert_allclose(a, _action(t))
