"""End-to-end check against real robosuite 1.4 (skipped when robosuite is not installed).

Panda, OSC_POSE, a fixed scripted motion, no policy. The quantity is the mean distance
between the end-effector path with the transmission model and the path of the unmodified
robot, over 100 control steps.

Thresholds are regression guards set from the 2026-12-22 investigation: with the v0.1.1
bug the near-zero-backlash error was ~60 mm and did not grow with b; with the fix it is
~10 mm and grows with b (sim/scripts/check_transmission_timing.py prints the full table).

Install for this test:  pip install robosuite==1.4.0 mujoco==2.3.7 "numpy<2"  (Python 3.10)
"""
import numpy as np
import pytest

suite = pytest.importorskip("robosuite")

from degradation_injection import JointTorqueTransmissionAdapter, attach_transmission_adapter  # noqa: E402

T = 100
SEEDS = (0, 1)
NEAR_ZERO_B = 1e-4          # "model on, ~zero backlash" control condition
LARGE_B = 0.5
NEAR_ZERO_MAX_MM = 20.0


def _action(t):
    w = 2 * np.pi * t / 40.0
    return np.array([0.6 * np.sin(w), 0.6 * np.cos(w), 0.4 * np.sin(2 * w), 0, 0, 0.3 * np.sin(w), -1.0])


@pytest.fixture(scope="module")
def env():
    e = suite.make("Lift", robots="Panda",
                   controller_configs=suite.load_controller_config(default_controller="OSC_POSE"),
                   has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                   control_freq=20, horizon=10_000, ignore_done=True)
    yield e
    e.close()


def _rollout(env, seed, b=None):
    np.random.seed(seed)
    env.reset()
    robot = env.robots[0]
    if b is not None:
        attach_transmission_adapter(robot, JointTorqueTransmissionAdapter(n_joints=7), backlash_rad_fn=lambda: b)
    path, t_int = [], []
    for t in range(T):
        obs, *_ = env.step(_action(t))
        path.append(obs["robot0_eef_pos"].copy())
        if b is not None:
            t_int.append(robot._last_transmission_diagnostics["phys_t_integrated"])
    return np.array(path), t_int


def _mean_err_mm(env, b):
    errs = []
    for s in SEEDS:
        base, _ = _rollout(env, s)
        path, _ = _rollout(env, s, b)
        errs.append(np.mean(np.linalg.norm(path - base, axis=1)) * 1000)
    return float(np.mean(errs))


def test_integrated_time_equals_control_timestep(env):
    assert env.control_timestep / env.model_timestep == pytest.approx(25)
    _, t_int = _rollout(env, 0, b=0.05)
    assert np.allclose(t_int, env.control_timestep, atol=1e-12)


def test_near_zero_backlash_tracks_unmodified_robot(env):
    err = _mean_err_mm(env, NEAR_ZERO_B)
    assert err < NEAR_ZERO_MAX_MM, f"mean end-effector error at b={NEAR_ZERO_B} is {err:.1f} mm"


def test_error_grows_with_backlash(env):
    small, large = _mean_err_mm(env, NEAR_ZERO_B), _mean_err_mm(env, LARGE_B)
    assert large > 2 * small, f"b={LARGE_B}: {large:.1f} mm vs b={NEAR_ZERO_B}: {small:.1f} mm"
