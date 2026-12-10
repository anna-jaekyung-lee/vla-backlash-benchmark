"""Run one trial on the rig and log every sample.

Real rig:
  python run_trial.py --servo-port /dev/ttyUSB0 --encoder-port /dev/ttyACM0 --servo-id 1 \
      --level L2 --load nuts8 --session S1 --profile "h3:K=16,speed=15" --rep 1
Dry run without hardware (simulated rig with a 2.86-degree gap):
  python run_trial.py --sim --sim-gap 2.86 --servo-id 1 --level L2 --load nuts8 --session S1 --profile char

Each trial:
  1. checks voltage (4.5-5.5 V), servo hardware error (must be 0), encoder status
  2. moves slowly to 5 degrees below the profile start, then up to the start, so the rotor
     is always seated on the + flank before the profile begins (phase "pre")
  3. runs the profile, streaming goal positions and logging servo + encoder each tick (phase "run")
  4. writes <out>/<trial_id>.csv and <trial_id>.json (metadata) and turns the torque off
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

import profiles
from rig_io import Rig, SimRig

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "..", "data", "raw")
CONFIG = os.path.join(HERE, "..", "data", "rig_config.json")
FIELDS = ["phase", "t", "goal_deg", "servo_deg", "servo_counts", "servo_vel_rpm", "servo_current_mA",
          "enc_raw", "enc_deg", "enc_status", "enc_crc_ok", "t_pico_us", "dt_servo_ms", "dt_enc_ms"]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def load_home(servo_id):
    try:
        with open(CONFIG) as f:
            return json.load(f)["home_counts"][str(servo_id)]
    except (OSError, KeyError):
        raise SystemExit(f"no home position for servo {servo_id} in {CONFIG}; run find_home.py first")


def move(rig, rows, a, b, speed, phase, rate):
    """Smooth move a -> b at `speed` deg/s (cosine velocity profile), logging as `phase`."""
    dur = max(0.3, abs(b - a) / speed * 1.6)
    t0 = rig.now()
    n = int(dur * rate)
    for i in range(n + 1):
        s = i / n
        goal = a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * s))
        rig.command(goal)
        rows.append({"phase": phase, "t": rig.now() - t0, "goal_deg": goal, **rig.read()})
        rig.wait_until(t0 + (i + 1) / rate)


def run(rig, prof, rate):
    rows = []
    cur = rig.read()["servo_deg"]
    approach = prof.start - 5.0
    move(rig, rows, cur, approach, 20.0, "pre", rate)
    move(rig, rows, approach, prof.start, 5.0, "pre", rate)
    t_hold = rig.now()
    while rig.now() < t_hold + 0.5:                       # settle
        rig.command(prof.start)
        rows.append({"phase": "pre", "t": 0.0, "goal_deg": prof.start, **rig.read()})
        rig.wait_until(rig.now() + 1 / rate)
    t0 = rig.now()
    n = int(prof.duration * rate)
    late = 0
    for i in range(n + 1):
        tr = i / rate
        goal = prof.pos(tr)
        rig.command(goal)
        r = rig.read()
        rows.append({"phase": "run", "t": rig.now() - t0, "goal_deg": goal, **r})
        if rig.now() > t0 + (i + 1) / rate:
            late += 1
        rig.wait_until(t0 + (i + 1) / rate)
    return rows, late


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--servo-port"); ap.add_argument("--encoder-port")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--servo-id", type=int, required=True)
    ap.add_argument("--level", required=True, help="L0..L3 (rotor notch pair in use)")
    ap.add_argument("--load", default="nuts8", help="nuts8 or nuts0 (M8 nuts in the load disk)")
    ap.add_argument("--session", required=True, help="assembly session, e.g. S1")
    ap.add_argument("--profile", required=True, help="see profiles.from_spec, e.g. char, h3:K=16,speed=15")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--rate", type=float, default=100.0, help="control/logging rate, Hz")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--note", default="")
    ap.add_argument("--sim", action="store_true", help="use the simulated rig")
    ap.add_argument("--sim-gap", type=float, default=2.86, help="simulated free play, deg")
    ap.add_argument("--sim-seed", type=int, default=0)
    ap.add_argument("--sim-inertia", type=float, default=8.6e-5)
    a = ap.parse_args()

    prof = profiles.from_spec(a.profile)
    if a.sim:
        rig = SimRig(gap_deg=a.sim_gap, seed=a.sim_seed, inertia=a.sim_inertia, start_deg=prof.start - 10)
        home = rig.home
    else:
        if not (a.servo_port and a.encoder_port):
            sys.exit("give --servo-port and --encoder-port (or --sim)")
        home = load_home(a.servo_id)
        rig = Rig(a.servo_port, a.encoder_port, a.servo_id, home, a.baud)

    try:
        st = rig.status()
        problems = []
        if not 4.5 <= st["voltage_V"] <= 5.5:
            problems.append(f"supply {st['voltage_V']} V (expected 5 V)")
        if st["hardware_error"]:
            problems.append(f"servo hardware error {st['hardware_error']:#04x}")
        if st["enc_status"] & 0b110:
            problems.append(f"encoder status {st['enc_status']:#05b} (weak field or under-voltage)")
        if problems:
            sys.exit("pre-check failed: " + "; ".join(problems))

        rows, late = run(rig, prof, a.rate)
    finally:
        rig.close()

    run_rows = [r for r in rows if r["phase"] == "run"]
    dts = np.diff([r["t"] for r in run_rows])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    prof_tag = prof.name.replace(".", "p")
    trial_id = f"s{a.servo_id}_{a.level}_{a.load}_{a.session}_{prof_tag}_r{a.rep}_{stamp}" + ("_SIM" if a.sim else "")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, trial_id + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    meta = {
        "trial_id": trial_id, "simulated": a.sim, "servo_id": a.servo_id, "level": a.level, "load": a.load,
        "session": a.session, "rep": a.rep, "profile": prof.name, "profile_spec": a.profile,
        "profile_params": prof.params, "profile_duration_s": prof.duration, "profile_travel_deg": prof.travel(),
        "profile_reversals": prof.reversals(), "rate_hz": a.rate, "home_counts": home,
        "loop_dt_ms_median": float(np.median(dts) * 1e3), "loop_dt_ms_p99": float(np.percentile(dts, 99) * 1e3),
        "late_ticks": late, "n_run_samples": len(run_rows),
        "enc_crc_fail_fraction": float(np.mean([1 - r["enc_crc_ok"] for r in run_rows])),
        "precheck": st, "git_commit": git_commit(), "host": platform.platform(), "note": a.note,
        "sim_params": {"gap_deg": a.sim_gap, "seed": a.sim_seed, "inertia": a.sim_inertia} if a.sim else None,
        "started": stamp,
    }
    with open(os.path.join(a.out, trial_id + ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    slow = meta["loop_dt_ms_median"] > 1.5 * 1000 / a.rate
    print(f"{trial_id}: {len(run_rows)} samples, loop median {meta['loop_dt_ms_median']:.1f} ms"
          f"{'  (SLOWER THAN TARGET; see build guide, USB latency)' if slow else ''}, "
          f"CRC failures {meta['enc_crc_fail_fraction']:.1%}")


if __name__ == "__main__":
    main()
