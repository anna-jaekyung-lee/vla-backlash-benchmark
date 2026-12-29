"""Policy replay profiles for H2 (hardware/protocol-h2.md): the rule that turns recorded policy
episodes into rig profiles, fixed in this file before the episodes are recorded.

Input: the .npz files the simulation's trajectory option writes (sim/degradation_injection.py,
LIBERO_TRAJECTORY_SAVE_DIR), one per episode, recorded at b = 1e-4 with no compensation and named
<policy>_<taskkey>_<instance>_<counter>.npz. Per policy and task:

1. The first episode (counter 0000), whatever its outcome (recorded in the metadata).
2. The motor-side angle of each joint at each policy step (20 Hz): link_pos + relative_displacement.
3. The joint with the most reversals. A reversal is counted when the angle moves at least 0.5 deg
   back from its last extremum; ties go to the lower joint index.
4. That joint's angle, offset to start at 0 and mirrored if its first 0.5 deg excursion is
   negative (rig profiles start in the + direction, with the rotor seated on the + flank),
   interpolated to 1 kHz by PCHIP (monotone between samples: no extrema are added), in real time.
5. If its peak |angle| exceeds 120 deg or its peak speed 180 deg/s, the whole trace is scaled by one
   factor so that both fit; the factor is recorded.

The rig reproduces the joint's motion pattern only, not the Panda's torques or inertia.

  python hardware/scripts/replay.py <dir with the .npz files> <out dir>    (writes <policy>_<task>.csv/.json)
  profiles.from_spec("replay:file=<path to a .csv>")                       (used by run_trial.py)
"""
import argparse
import glob
import hashlib
import json
import os
import re

import numpy as np

SRC_DT = 0.05          # policy step of the recorded episodes (20 Hz)
HYST_DEG = 0.5         # reversal hysteresis
MAX_DEG = 120.0        # rig limits for a replay
MAX_DEG_S = 180.0
OUT_DT = 0.001         # profiles.DT
NAME = re.compile(r"^(?P<policy>[a-z0-9]+)_(?P<task>[a-z0-9]+)_(?P<inst>[0-9a-f]+)_(?P<n>\d{4})\.npz$")


def turning_points(x, h=HYST_DEG):
    """Indices of the extrema between moves of at least h in alternating directions, and the
    direction of the first move (+1, -1, or 0 if the angle never moves h)."""
    d, ext, first, pts = 0, 0, 0, []
    for i, v in enumerate(x):
        if d == 0:
            if v - x[0] >= h:
                d = first = 1
                ext = i
            elif x[0] - v >= h:
                d = first = -1
                ext = i
            continue
        if d * (v - x[ext]) > 0:
            ext = i
        elif d * (x[ext] - v) >= h:
            pts.append(ext)
            d, ext = -d, i
    return pts, first


def count_reversals(x, h=HYST_DEG):
    return len(turning_points(np.asarray(x, dtype=float), h)[0])


def select_joint(motor_deg):
    """Index (0-based) of the joint with the most reversals; ties to the lower index."""
    counts = [count_reversals(motor_deg[:, j]) for j in range(motor_deg.shape[1])]
    return int(np.argmax(counts)), counts


def motor_side_deg(npz):
    return np.degrees(np.asarray(npz["link_pos"], float) + np.asarray(npz["relative_displacement"], float))


def _pchip(t, y, tq):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(t, y)(tq)


def make_trace(x_src_deg, src_dt=SRC_DT):
    """Rig profile (t, x) at 1 kHz from one joint's angle at the policy rate, and its metadata."""
    x = np.asarray(x_src_deg, dtype=float) - float(x_src_deg[0])
    _, first = turning_points(x)
    sign = -1.0 if first < 0 else 1.0
    x = sign * x
    t_src = np.arange(len(x)) * src_dt
    t = np.arange(0.0, t_src[-1] + OUT_DT / 2, OUT_DT)
    y = _pchip(t_src, x, t)
    peak, speed = float(np.max(np.abs(y))), float(np.max(np.abs(np.diff(y))) / OUT_DT)
    scale = min(1.0, MAX_DEG / peak if peak > 0 else 1.0, MAX_DEG_S / speed if speed > 0 else 1.0)
    y = scale * y
    meta = dict(sign=sign, scale=scale, peak_deg=peak * scale, peak_deg_s=speed * scale,
                duration_s=float(t[-1]), reversals_src=count_reversals(x), reversals=count_reversals(y))
    return t, y, meta


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build(src_dir, out_dir):
    """Apply the rule to every <policy>_<task> in src_dir; returns the written profile paths."""
    groups = {}
    for path in sorted(glob.glob(os.path.join(src_dir, "*.npz"))):
        m = NAME.match(os.path.basename(path))
        if not m:
            raise ValueError(f"unexpected file name {os.path.basename(path)}")
        groups.setdefault((m["policy"], m["task"]), []).append((m["inst"], int(m["n"]), path))
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for (policy, task), files in sorted(groups.items()):
        if len({inst for inst, _, _ in files}) != 1:
            raise ValueError(f"{policy}_{task}: episodes from more than one environment; record with n_envs=1")
        first = [p for _, n, p in files if n == 0]
        if not first:
            raise ValueError(f"{policy}_{task}: no episode 0000")
        with np.load(first[0]) as z:
            motor = motor_side_deg(z)
            success = int(np.asarray(z["true_success"]))
            b = float(np.max(z["backlash_rad"]))
        joint, counts = select_joint(motor)
        t, y, meta = make_trace(motor[:, joint])
        stem = os.path.join(out_dir, f"{policy}_{task}")
        np.savetxt(stem + ".csv", np.column_stack([t, y]), fmt="%.3f,%.5f", header="t_s,deg", comments="")
        meta.update(policy=policy, task=task, source=os.path.basename(first[0]), source_sha256=sha256(first[0]),
                    episode_success=success, backlash_rad=b, joint=joint + 1, reversals_by_joint=counts,
                    rule="hardware/scripts/replay.py")
        with open(stem + ".json", "w") as f:
            json.dump(meta, f, indent=1)
        written.append(stem + ".csv")
    return written


def load(path):
    """Profile for run_trial.py from a replay .csv."""
    from profiles import Profile
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    stem = os.path.splitext(os.path.basename(path))[0]
    return Profile(f"replay-{stem}", d[:, 0], d[:, 1], dict(file=os.path.basename(path), sha256=sha256(path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    for p in build(a.src_dir, a.out_dir):
        with open(p[:-4] + ".json") as f:
            m = json.load(f)
        print(f"{os.path.basename(p)}: joint {m['joint']}, {m['reversals']} reversals, scale {m['scale']:.3f}, "
              f"{m['duration_s']:.1f} s, peak {m['peak_deg']:.1f} deg / {m['peak_deg_s']:.0f} deg/s")


if __name__ == "__main__":
    main()
