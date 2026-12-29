"""Command profiles for the rig, in degrees relative to the home position.

Every profile is built from a velocity schedule: equal-length segments of constant speed with
alternating direction, corners rounded by a raised-cosine blend of width `tau`, integrated to
position, and rescaled so the total commanded travel is exact. Every profile starts and ends at
rest and starts moving in the + direction (the rotor is seated on the + flank beforehand).

  characterization(amp, speed, cycles)   triangle between -amp and +amp (H1: measure the gap)
  reversal_schedule(K, travel, speed)    H3: K segments, K-1 reversals, same travel/speed/duration
                                         for every K; oscillates between -L/2 and +L/2, L = travel/K
  linearity(span, speed)                 one slow pass forward and back (encoder vs servo over a turn)
  chirp(f0, f1, amp, duration)           H2 identification data (sine sweep)
  replay:file=<csv>                      H2 held-out data: a recorded policy joint (replay.py); the
                                         exception to the rules above, it is played as recorded
"""
import math
from dataclasses import dataclass, field

import numpy as np

DT = 0.001


@dataclass
class Profile:
    name: str
    t: np.ndarray            # time grid, s
    x: np.ndarray            # position, deg
    params: dict = field(default_factory=dict)

    @property
    def duration(self):
        return float(self.t[-1])

    @property
    def start(self):
        return float(self.x[0])

    def pos(self, t):
        return float(np.interp(t, self.t, self.x))

    def travel(self):
        return float(np.sum(np.abs(np.diff(self.x))))

    def reversals(self):
        v = np.diff(self.x)
        s = np.sign(v[np.abs(v) > 1e-9])
        return int(np.sum(s[1:] != s[:-1]))


def _segments(n_seg, seg_time, speed, tau):
    total = n_seg * seg_time
    t = np.arange(-tau, total + tau + DT, DT)
    sq = np.zeros_like(t)
    inside = (t >= 0) & (t < total)
    k = np.floor(t[inside] / seg_time).astype(int)
    sq[inside] = np.where(k % 2 == 0, 1.0, -1.0)
    n = max(3, int(round(tau / DT)))
    kern = 0.5 - 0.5 * np.cos(2 * math.pi * np.arange(n) / (n - 1))
    kern /= kern.sum()
    v = speed * np.convolve(sq, kern, mode="same")
    t = t - t[0]
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * DT)])
    return t, x


def _scale_travel(x, target):
    return x * (target / float(np.sum(np.abs(np.diff(x)))))


def characterization(amp=25.0, speed=10.0, cycles=5, tau=0.15):
    seg_time = 2 * amp / speed
    t, x = _segments(2 * cycles, seg_time, speed, tau)
    x = _scale_travel(x, 4 * amp * cycles)
    x = x - (x.max() + x.min()) / 2
    default = (amp, speed, cycles, tau) == (25.0, 10.0, 5, 0.15)
    name = "char" if default else f"char_a{amp:g}_v{speed:g}_c{cycles}"     # e.g. H2's fast triangle
    return Profile(name, t, x, dict(amp=amp, speed=speed, cycles=cycles, tau=tau))


def reversal_schedule(K, travel=480.0, speed=15.0, tau=0.15):
    duration = travel / speed
    t, x = _segments(K, duration / K, speed, tau)
    L = travel / K
    x = _scale_travel(x, travel)
    x = x - (x.max() + x.min()) / 2           # centred oscillation between about -L/2 and +L/2
    return Profile(f"h3_K{K}_v{speed:g}", t, x, dict(K=K, travel=travel, speed=speed, tau=tau, L=L))


def linearity(span=400.0, speed=20.0, tau=0.3):
    t, x = _segments(2, span / speed, speed, tau)
    x = _scale_travel(x, 2 * span) - span / 2
    return Profile("linearity", t, x, dict(span=span, speed=speed, tau=tau))


def chirp(f0=0.2, f1=3.0, amp=10.0, duration=40.0):
    t = np.arange(0, duration + DT, DT)
    phase = 2 * math.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * duration))
    env = np.minimum(1.0, np.minimum(t, duration - t) / 1.0)      # 1 s fade in/out
    x = amp * env * np.sin(phase)
    return Profile("chirp", t, x, dict(f0=f0, f1=f1, amp=amp, duration=duration))


def from_spec(spec):
    """'char' | 'char:amp=25,speed=10,cycles=5' | 'h3:K=16,speed=15' | 'linearity' | 'chirp'
    | 'replay:file=<path>' (H2 policy replay, hardware/scripts/replay.py)"""
    name, _, rest = spec.partition(":")
    if name == "replay":
        import replay
        key, _, path = rest.partition("=")
        if key != "file" or not path:
            raise ValueError("use replay:file=<path to a replay .csv>")
        return replay.load(path)
    kw = {}
    for item in filter(None, rest.split(",")):
        k, v = item.split("=")
        kw[k.strip()] = float(v)
    if "cycles" in kw:
        kw["cycles"] = int(kw["cycles"])
    if "K" in kw:
        kw["K"] = int(kw["K"])
    builders = {"char": characterization, "h3": reversal_schedule, "linearity": linearity, "chirp": chirp}
    if name not in builders:
        raise ValueError(f"unknown profile {name!r}; use one of {sorted(builders)}")
    return builders[name](**kw)
