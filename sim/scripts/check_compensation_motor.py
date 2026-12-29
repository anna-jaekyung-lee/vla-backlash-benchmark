"""Compensation with no link-side encoder: end-effector path error on a scripted motion, no policy.

Same scripted motion and measure as check_compensation.py and check_compensation_sensing.py: the
mean distance (mm) between the end-effector path with the transmission model and the unmodified
robot's path, over 5 seeds; `a` is the share of (substep, joint) pairs with the compensator on.
Columns: no compensation; v0.3c (exact sensing); v0.5 `good` (motor and link encoders); and the
motor-only compensator of sim/compensation_motor.py with its presets, each with its own calibration.
Alternatives used to choose the design: --columns off exact g-30hz g-guard0 g-guard0.1 g-guard0.3
g-coast p-40hz. Gains are v0.3c's throughout. The result is in docs/plan-v0.6.md.

Setup (Python 3.10):  pip install robosuite==1.4.0 mujoco==2.3.7 "numpy<2"
Run from the repo root: python sim/scripts/check_compensation_motor.py [--seeds 5] [--columns ...]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import check_compensation as cc  # noqa: E402

from compensation import CompensatedTransmissionAdapter, CompensationConfig  # noqa: E402
from compensation_motor import PRESETS as MOTOR, MotorOnlyCompensatedAdapter, calibrate, replace  # noqa: E402
from compensation_sensing import PRESETS as SENSED, SensedCompensatedAdapter  # noqa: E402
from degradation_injection import attach_transmission_adapter  # noqa: E402


def motor(sense):
    def make(s, b):
        return MotorOnlyCompensatedAdapter(7, compensation=CompensationConfig(), sensing=sense,
                                           model=calibrate(b, sense), rng=np.random.default_rng(1000 + s))
    return make


G, P = MOTOR["good"], MOTOR["poor"]
COLUMNS = {
    "off": lambda s, b: CompensatedTransmissionAdapter(7, compensation=CompensationConfig(mode="none")),
    "exact": lambda s, b: CompensatedTransmissionAdapter(7, compensation=CompensationConfig()),
    "v05good": lambda s, b: SensedCompensatedAdapter(7, compensation=CompensationConfig(), sensing=SENSED["good"],
                                                     rng=np.random.default_rng(1000 + s)),
    "motor": motor(G),
    "motor_poor": motor(P),
    "g-30hz": motor(replace(G, observer_hz=30.0)),
    "g-guard0": motor(replace(G, guard=0.0)),
    "g-guard0.1": motor(replace(G, guard=0.1)),
    "g-guard0.3": motor(replace(G, guard=0.3)),
    "g-coast": motor(replace(G, link_model="coast")),
    "p-40hz": motor(replace(P, observer_hz=40.0)),
}
MAIN = ["off", "exact", "v05good", "motor", "motor_poor"]


def rollout(env, seed, b, make_adapter):
    np.random.seed(seed)
    env.reset()
    robot = env.robots[0]
    attach_transmission_adapter(robot, make_adapter(seed, b), backlash_rad_fn=lambda: b)
    path, active = [], []
    for t in range(cc.T):
        obs, *_ = env.step(cc.action(t))
        path.append(obs["robot0_eef_pos"].copy())
        active.append(robot._last_transmission_diagnostics.get("comp_active_frac", 0.0))
    return np.array(path), float(np.mean(active))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--columns", nargs="*", default=MAIN, choices=list(COLUMNS))
    ap.add_argument("--b", nargs="*", type=float, default=cc.B_VALUES)
    a = ap.parse_args()
    seeds = range(a.seeds)
    env = cc.make_env()
    base = {s: cc.rollout(env, s)[0] for s in seeds}
    print("b       " + "  ".join(f"{k:>13s}" for k in a.columns), flush=True)
    for b in a.b:
        cells = []
        for k in a.columns:
            errs, act = [], []
            for s in seeds:
                p, f = rollout(env, s, b, COLUMNS[k])
                errs.append(np.mean(np.linalg.norm(p - base[s], axis=1)) * 1000)
                act.append(f)
            cells.append(f"{np.mean(errs):6.1f}mm a{np.mean(act):.2f}")
        print(f"{b:<7g} " + "  ".join(f"{c:>13s}" for c in cells), flush=True)
    env.close()


if __name__ == "__main__":
    main()
