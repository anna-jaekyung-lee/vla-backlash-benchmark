"""Servo-side bring-up check that needs no encoder magnet (and no Pico).

Runs a profile on the servo alone, exactly as run_trial.py would stream it, and reports
  - loop timing (median / p99 / late ticks): the U2D2 latency problem shows up here
  - how well the servo tracks the commanded profile
  - motor current over the motion (plotted raw and smoothed). Exploratory only: the load
    torque is small next to the servo's own gearbox friction, so the free play may or may not
    be visible from the servo side. The encoder is the real measurement.

Usage (rotor on, deck optional, find_home.py done for this servo):
  python servo_only_check.py --port <u2d2 port> --id 1 --level L3
  python servo_only_check.py --sim --level L3          # dry run on the simulated rig

Output goes to hardware/data/sim_dryrun/servo_only/ (ignored by git): this is not
experiment data and is never analysed with it.
"""
import argparse
import csv
import json
import os
from datetime import datetime

import numpy as np

import profiles
from run_trial import load_home, run
from rig_io import SERVO_COUNTS, Servo, SimRig

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "sim_dryrun", "servo_only")
FIELDS = ["phase", "t", "goal_deg", "servo_deg", "servo_counts", "servo_vel_rpm", "servo_current_mA",
          "dt_servo_ms"]


class ServoOnlyRig:
    """Same interface as rig_io.Rig, without the encoder."""

    def __init__(self, port, dxl_id, home_counts, baud):
        import time
        self._time = time
        self.servo = Servo(port, dxl_id, baud)
        self.home = int(home_counts)
        self.servo.prepare()

    def now(self):
        return self._time.perf_counter()

    def command(self, deg):
        self.servo.command_counts(self.home + round(deg * SERVO_COUNTS / 360.0))

    def read(self):
        t0 = self._time.perf_counter()
        pos, vel, cur = self.servo.read_state()
        t1 = self._time.perf_counter()
        return {"dt_servo_ms": (t1 - t0) * 1e3, "servo_counts": pos,
                "servo_deg": (pos - self.home) * 360.0 / SERVO_COUNTS,
                "servo_vel_rpm": vel * 0.229, "servo_current_mA": cur * 1.0}

    def wait_until(self, t):
        while True:
            dt = t - self._time.perf_counter()
            if dt <= 0:
                return
            self._time.sleep(dt - 0.0015 if dt > 0.002 else 0)

    def status(self):
        s = self.servo
        return {"voltage_V": s.get("present_input_voltage") / 10.0,
                "temperature_C": s.get("present_temperature"),
                "hardware_error": s.get("hardware_error"), **s.gains()}

    def close(self):
        self.servo.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--level", default="L3", help="which rotor level is on (only recorded)")
    ap.add_argument("--profile", default="char")
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    prof = profiles.from_spec(a.profile)
    if a.sim:
        rig = SimRig(gap_deg=5.73, start_deg=prof.start - 10)
        st = {"voltage_V": 5.0, "hardware_error": 0, "simulated": True}
    else:
        if not a.port:
            raise SystemExit("give --port (the U2D2) or --sim")
        rig = ServoOnlyRig(a.port, a.id, load_home(a.id), a.baud)
        st = rig.status()
    try:
        problems = []
        if not 4.5 <= st["voltage_V"] <= 5.5:
            problems.append(f"supply {st['voltage_V']} V (expected 5 V)")
        if st["hardware_error"]:
            problems.append(f"servo hardware error {st['hardware_error']:#04x}")
        if problems:
            raise SystemExit("pre-check failed: " + "; ".join(problems))
        print(f"supply {st['voltage_V']:.1f} V, hardware error 0. Running '{prof.name}' "
              f"({prof.duration:.0f} s, {prof.reversals()} reversals) ...")
        rows, late = run(rig, prof, a.rate)
    finally:
        rig.close()

    r = [x for x in rows if x["phase"] == "run"]
    t = np.array([x["t"] for x in r])
    goal = np.array([x["goal_deg"] for x in r])
    pos = np.array([x["servo_deg"] for x in r])
    cur = np.array([x["servo_current_mA"] for x in r])
    dts = np.diff(t) * 1e3
    err = goal - pos

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"servo{a.id}_{a.level}_{prof.name}_{stamp}" + ("_SIM" if a.sim else "")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = {
        "name": name, "simulated": a.sim, "servo_id": a.id, "level": a.level, "profile": prof.name,
        "rate_hz": a.rate, "precheck": st,
        "loop_dt_ms_median": float(np.median(dts)), "loop_dt_ms_p99": float(np.percentile(dts, 99)),
        "late_ticks": late, "n_samples": len(r),
        "servo_read_ms_median": float(np.median([x["dt_servo_ms"] for x in r])),
        "tracking_err_deg_rms": float(np.sqrt(np.mean(err ** 2))),
        "tracking_err_deg_max": float(np.max(np.abs(err))),
        "current_mA_median_abs": float(np.median(np.abs(cur))),
        "current_mA_max_abs": float(np.max(np.abs(cur))),
    }
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(summary, f, indent=2)

    target = 1000 / a.rate
    ok_loop = summary["loop_dt_ms_median"] <= 1.2 * target
    print(f"\nloop: median {summary['loop_dt_ms_median']:.1f} ms (target {target:.0f}), "
          f"p99 {summary['loop_dt_ms_p99']:.1f} ms, late ticks {late}/{len(r)}  "
          f"-> {'OK' if ok_loop else 'SLOW: lower the U2D2 latency timer (build guide, step 5)'}")
    print(f"servo read: median {summary['servo_read_ms_median']:.1f} ms per sample")
    print(f"tracking: rms {summary['tracking_err_deg_rms']:.2f} deg, max {summary['tracking_err_deg_max']:.2f} deg")
    print(f"current: median |I| {summary['current_mA_median_abs']:.0f} mA, max |I| {summary['current_mA_max_abs']:.0f} mA")
    print(f"saved {os.path.normpath(os.path.join(OUT, name))}.csv / .json")

    if not a.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("(matplotlib not installed: no plot)")
            return
        fig, ax = plt.subplots(3, 1, figsize=(9, 9), constrained_layout=True)
        ax[0].plot(t, goal, lw=1, label="commanded")
        ax[0].plot(t, pos, lw=1, label="servo position")
        ax[0].set_ylabel("deg"); ax[0].legend(); ax[0].set_title(name)
        k = max(1, int(0.15 * a.rate))                      # 150 ms moving average
        cur_s = np.convolve(cur, np.ones(k) / k, mode="same")
        ax[1].plot(t, cur, lw=0.5, alpha=0.35, label="raw")
        ax[1].plot(t, cur_s, lw=1.2, label="150 ms average")
        ax[1].set_ylabel("current, mA"); ax[1].set_xlabel("time, s"); ax[1].legend()
        ax[2].plot(pos, cur_s, lw=0.8)
        ax[2].set_xlabel("servo position, deg"); ax[2].set_ylabel("current (150 ms avg), mA")
        ax[2].set_title("current vs position (exploratory)", fontsize=9)
        png = os.path.join(OUT, name + ".png")
        fig.savefig(png, dpi=110)
        print(f"plot: {os.path.normpath(png)}")


if __name__ == "__main__":
    main()
