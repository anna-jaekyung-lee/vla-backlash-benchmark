"""How much does v0.3c compensation reduce the end-effector path error, and how were its gains chosen?

Same setup as check_transmission_timing.py: a Panda under OSC_POSE in robosuite's Lift task,
a fixed scripted motion, no policy and no task outcome. For each backlash width b, the mean
distance (mm) between the end-effector path with the transmission model and the unmodified
robot's path, without compensation and with several gain settings. The default in
sim/compensation.py is the row's "K1e3 D60 db1" column. `a` is the share of (substep, joint)
pairs in which the compensator was on.

Setup (Python 3.10):  pip install robosuite==1.4.0 mujoco==2.3.7 "numpy<2"
Run from the repo root: python sim/scripts/check_compensation.py [--seeds 5]   (~10 minutes)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import robosuite as suite  # noqa: E402

from compensation import CompensatedTransmissionAdapter, CompensationConfig  # noqa: E402
from degradation_injection import attach_transmission_adapter  # noqa: E402

T = 100
B_VALUES = [1e-4, 0.05, 0.1, 0.2, 0.3, 0.5]
CONFIGS = {
    "off": CompensationConfig(mode="none"),
    "K1e3 D60 db1": CompensationConfig(),                                   # default
    "K5e2 D45 db1": CompensationConfig(stiffness=5e2, damping=45),
    "K1.5e3 D75 db1": CompensationConfig(stiffness=1.5e3, damping=75),
    "K1e3 D60 db2": CompensationConfig(torque_deadband=2.0),
    "K2e4 D300 db0": CompensationConfig(stiffness=2e4, damping=300, torque_deadband=1e-3),
}


def make_env():
    return suite.make("Lift", robots="Panda",
                      controller_configs=suite.load_controller_config(default_controller="OSC_POSE"),
                      has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                      control_freq=20, horizon=10_000, ignore_done=True)


def action(t):
    w = 2 * np.pi * t / 40.0
    return np.array([0.6 * np.sin(w), 0.6 * np.cos(w), 0.4 * np.sin(2 * w), 0, 0, 0.3 * np.sin(w), -1.0])


def rollout(env, seed, b=None, comp=None):
    np.random.seed(seed)
    env.reset()
    robot = env.robots[0]
    if b is not None:
        attach_transmission_adapter(robot, CompensatedTransmissionAdapter(7, compensation=comp),
                                    backlash_rad_fn=lambda: b)
    path, active = [], []
    for t in range(T):
        obs, *_ = env.step(action(t))
        path.append(obs["robot0_eef_pos"].copy())
        if b is not None:
            active.append(robot._last_transmission_diagnostics["comp_active_frac"])
    return np.array(path), (float(np.mean(active)) if active else 0.0)


def mean_error_mm(env, seeds, b, comp, base):
    errs, act = [], []
    for s in seeds:
        p, a = rollout(env, s, b, comp)
        errs.append(np.mean(np.linalg.norm(p - base[s], axis=1)) * 1000)
        act.append(a)
    return float(np.mean(errs)), float(np.mean(act))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    seeds = range(a.seeds)
    env = make_env()
    base = {s: rollout(env, s)[0] for s in seeds}
    print("b       " + "  ".join(f"{k:>18s}" for k in CONFIGS))
    for b in B_VALUES:
        cells = [mean_error_mm(env, seeds, b, c, base) for c in CONFIGS.values()]
        print(f"{b:<7g} " + "  ".join(f"{e:9.1f}mm a={x:.2f}" for e, x in cells), flush=True)
    env.close()


if __name__ == "__main__":
    main()
