"""Does the v0.3c compensator survive realistic sensing? End-effector path error, no policy.

Same scripted motion and measure as check_compensation.py: mean distance (mm) between the
end-effector path with the transmission model and the unmodified robot's path. Columns: no
compensation; the v0.3c compensator with exact sensing; the presets of sim/compensation_sensing.py
(`good`, `poor`: realistic sensing, law `robust`); and v0.3c's law with `good` sensing, which is what
the `robust` law was chosen against. Gains are not changed.

Setup (Python 3.10):  pip install robosuite==1.4.0 mujoco==2.3.7 "numpy<2"
Run from the repo root: python sim/scripts/check_compensation_sensing.py [--seeds 5]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import check_compensation as cc  # noqa: E402

from compensation import CompensatedTransmissionAdapter, CompensationConfig  # noqa: E402
from compensation_sensing import PRESETS, SensedCompensatedAdapter, replace  # noqa: E402
from degradation_injection import attach_transmission_adapter  # noqa: E402

COLUMNS = {
    "off": lambda s: CompensatedTransmissionAdapter(7, compensation=CompensationConfig(mode="none")),
    "exact": lambda s: CompensatedTransmissionAdapter(7, compensation=CompensationConfig()),
    "good": lambda s: SensedCompensatedAdapter(7, compensation=CompensationConfig(), sensing=PRESETS["good"],
                                               rng=np.random.default_rng(1000 + s)),
    "poor": lambda s: SensedCompensatedAdapter(7, compensation=CompensationConfig(), sensing=PRESETS["poor"],
                                               rng=np.random.default_rng(1000 + s)),
    "good/v03c": lambda s: SensedCompensatedAdapter(7, compensation=CompensationConfig(),
                                                    sensing=replace(PRESETS["good"], law="v03c"),
                                                    rng=np.random.default_rng(1000 + s)),
}


def rollout(env, seed, b, make_adapter):
    np.random.seed(seed)
    env.reset()
    attach_transmission_adapter(env.robots[0], make_adapter(seed), backlash_rad_fn=lambda: b)
    path = []
    for t in range(cc.T):
        obs, *_ = env.step(cc.action(t))
        path.append(obs["robot0_eef_pos"].copy())
    return np.array(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    seeds = range(a.seeds)
    env = cc.make_env()
    base = {s: cc.rollout(env, s)[0] for s in seeds}
    print("b       " + "  ".join(f"{k:>9s}" for k in COLUMNS))  # noqa
    for b in cc.B_VALUES:
        cells = []
        for make in COLUMNS.values():
            errs = [np.mean(np.linalg.norm(rollout(env, s, b, make) - base[s], axis=1)) * 1000 for s in seeds]
            cells.append(np.mean(errs))
        print(f"{b:<7g} " + "  ".join(f"{e:7.1f}mm" for e in cells), flush=True)
    env.close()


if __name__ == "__main__":
    main()
