"""Simulated H2 trials for the tests: the rig stand-in (rig_io.SimRig), with an optional lag on the
encoder stream, written in run_trial.py's format."""
import csv
import json
import os

import numpy as np

import profiles
import run_trial
from rig_io import SimRig

GAPS = {"L0": 0.4, "L1": 1.15, "L2": 2.86, "L3": 5.73}

class SkewedSimRig(SimRig):
    """Encoder readings `skew` seconds old (the rotor stream lags)."""
    def __init__(self, skew=0.0, **kw):
        super().__init__(**kw)
        self.skew, self.hist_t, self.hist_q = skew, [0.0], [self.qr]
    def _step(self, dt):
        super()._step(dt)
        self.hist_t.append(self.t + dt); self.hist_q.append(self.qr)
        if len(self.hist_t) > 400:                      # keep the last 0.2 s
            del self.hist_t[:200], self.hist_q[:200]
    def read(self):
        if self.skew <= 0:
            return super().read()
        q = self.qr
        self.qr = float(np.interp(self.t - self.skew, self.hist_t, self.hist_q))
        try:
            return super().read()
        finally:
            self.qr = q

def make_trial(out, servo, level, session, spec, rep, rate=500, coulomb=0.004, viscous=2e-5, skew=0.0, seed=0, gap=None):
    rig = SkewedSimRig(skew=skew, gap_deg=gap if gap is not None else GAPS[level], coulomb=coulomb, viscous=viscous, seed=seed)
    prof = profiles.from_spec(spec)
    rows, late = run_trial.run(rig, prof, rate)
    tid = f"s{servo}_{level}_nuts8_{session}_{prof.name.replace('.', 'p')}_r{rep}_sim{seed}"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, tid + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=run_trial.FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, tid + ".json"), "w") as f:
        json.dump(dict(trial_id=tid, servo_id=servo, level=level, session=session, profile=prof.name, rep=rep, rate_hz=rate), f)
    return tid
