"""Reproduce the v0.1.1 timestep bug and its fix on plain robosuite (no LIBERO, no policy).

Prints, for a fixed scripted motion of a Panda under OSC_POSE in the Lift task:
  1. how many times the adapter is called per env.step() and how much time it integrates;
  2. the mean distance (mm) between the end-effector path with the transmission model and
     the unmodified robot's path, for several backlash widths b, with the v0.1.1 behaviour
     (dt = 0.05 s per call) and with the fix (dt = 0.002 s per call).

Setup (Python 3.10):  pip install robosuite==1.4.0 mujoco==2.3.7 "numpy<2"
Run from the repo root: python sim/scripts/check_transmission_timing.py [--seeds 8]
See docs/erratum-2026-12.md.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import robosuite as suite  # noqa: E402

from degradation_injection import JointTorqueTransmissionAdapter, attach_transmission_adapter  # noqa: E402

T = 100
B_VALUES = [1e-9, 1e-4, 0.01, 0.05, 0.1, 0.5, 1.0]


def make_env():
    return suite.make("Lift", robots="Panda",
                      controller_configs=suite.load_controller_config(default_controller="OSC_POSE"),
                      has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                      control_freq=20, horizon=10_000, ignore_done=True)


def action(t):
    w = 2 * np.pi * t / 40.0
    return np.array([0.6 * np.sin(w), 0.6 * np.cos(w), 0.4 * np.sin(2 * w), 0, 0, 0.3 * np.sin(w), -1.0])


def rollout(env, seed, b=None, dt=None, stats=None):
    np.random.seed(seed)
    env.reset()
    robot = env.robots[0]
    if b is not None:
        ad = JointTorqueTransmissionAdapter(n_joints=7)
        if stats is not None:
            orig = ad.step

            def counted(*a, **k):
                stats["calls"] += 1
                stats["t"] += k["dt"]
                return orig(*a, **k)
            ad.step = counted
        attach_transmission_adapter(robot, ad, backlash_rad_fn=lambda: b, physics_dt=dt)
    path = []
    for t in range(T):
        obs, *_ = env.step(action(t))
        path.append(obs["robot0_eef_pos"].copy())
    return np.array(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args()
    env = make_env()
    ctrl, phys = env.control_timestep, env.model_timestep
    print(f"robosuite {suite.__version__}: control timestep {ctrl} s, physics timestep {phys} s")
    for name, dt in [("v0.1.1 (dt = control period)", ctrl), ("fixed  (dt = physics step) ", phys)]:
        st = {"calls": 0, "t": 0.0}
        rollout(env, 0, b=0.05, dt=dt, stats=st)
        print(f"{name}: {st['calls'] / T:.0f} adapter calls and {st['t'] / T:.3f} s integrated per env.step()"
              f" (correct: {ctrl} s)")

    seeds = range(a.seeds)
    base = {s: rollout(env, s) for s in seeds}
    print(f"\nmean end-effector distance from the unmodified robot, mm (mean ± sd over {a.seeds} seeds)")
    print(f"{'b (rad)':>8}  {'v0.1.1':>15}  {'fixed':>15}")
    for b in B_VALUES:
        cells = []
        for dt in (ctrl, phys):
            e = [np.mean(np.linalg.norm(rollout(env, s, b=b, dt=dt) - base[s], axis=1)) * 1000 for s in seeds]
            cells.append(f"{np.mean(e):6.1f} ± {np.std(e):4.1f}")
        print(f"{b:>8g}  {cells[0]:>15}  {cells[1]:>15}", flush=True)


if __name__ == "__main__":
    main()
