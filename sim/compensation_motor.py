"""v0.6: backlash compensation with no link-side encoder.

The v0.3c compensator (sim/compensation.py) reads the gap delta = motor - link exactly; the v0.5
one (sim/compensation_sensing.py) reads it through a motor encoder and a link-side encoder. Many
joints have only the motor encoder. This module compensates from the motor side alone: the motor
encoder and the motor torque (current), both measured with the limits of the presets below, and a
calibration done beforehand.

Calibration (calibrate), once per robot, on the run's sensors:
- identify_motor: a bench test of the motor alone. A square-wave torque under a soft PD; inertia
  and damping by least squares from the measured torque and the encoder. A torque-sensor gain
  error scales both, so it cancels in the observer.
- identify_backlash: with the output locked, each motor is swept slowly back and forth; a load
  observer (below) finds each flank as the zero-load intercept of the load-position line just
  after contact; b_hat is the distance between the flanks, the median over three cycles. With the
  output free, a gravity-loaded link follows the motor and the gap never opens.
In this calibration b_hat was within 0.5% of b for b >= 0.05 rad with `good`, 1.1% with `poor`.

Run (MotorOnlyCompensatedAdapter), per joint, at each controller update:
- A load observer on the motor (position, velocity, load; triple pole at observer_hz; identified
  inertia and damping) estimates the transmitted torque. Beyond contact_thr (plus a share of the
  torque accelerating the motor, which model error turns into apparent load), for contact_confirm
  updates in a row, a flank is loaded on the side of its sign.
- The link estimate is put at motor -/+ b_hat / 2 on a detected contact, and otherwise follows a
  play operator: it stays put in the gap (`hold`) and is dragged along when the motor is more than
  b_hat / 2 from it.
- The control law is v0.3c's on these estimates, with v0.3c's gains, aimed short of the flank:

    tau_comp = K * (side * (b_hat / 2 - guard * b_hat) - delta_hat) - D * v_motor_hat,   |tau_comp| <= tau_max

  on while the command has a side, no contact is detected and the motor has not reached that
  aim; the command closes the rest. v_motor_hat is the differenced motor encoder, low-pass
  filtered at vel_cutoff as in v0.5. The torque is held between updates. Off for b_hat < b_min.

How the design was chosen (sim/scripts/check_compensation_motor.py; scripted motion, no policy):
the first versions made the path worse than no compensation. The causes, in order found: the
observer's forward-Euler position update and the nominal motor model read a motor accelerating
in the gap as a load of 3-5 Nm, hence contacts that were not there (fixed by a trapezoid update
and the identified model); the observer's velocity lagged too much for the damping term (the
differenced encoder is used instead); a fixed push used to finish a crossing hammered the flank;
and the link keeps moving while the motor crosses (0.01-0.03 rad on average on most joints, more
on the last wrist joint), so the aim is uncertain. With the true gap and contact the law matches v0.3c; with the estimates it overshoots
into a flank that has come closer. Stopping short (guard = 0.2) kept most of the benefit at
b = 0.3 and 0.5. Carrying the link on at an estimated velocity (`coast`) would be better in
principle (the link coasts almost at constant velocity in the gap), but the velocity could not
be estimated well enough from the motor and was worse than `hold`; it is kept as an option.

degradation_injection.py, compensation.py, compensation_sensing.py and monitor_intervention.py are
unchanged (their hashes are part of earlier pre-registrations). Configuration is by environment
variable: LIBERO_COMP_MOTOR=good|poor with LIBERO_COMPENSATION=gap_pd; when it is unset the v0.5
factory is used.
"""
import collections
import math
import os
from dataclasses import asdict, dataclass, replace

import numpy as np

import compensation_sensing
from compensation import CompensatedTransmissionAdapter, CompensatedTransmissionEnvWrapper, CompensationConfig
from degradation_injection import ContactState, TransmissionAdapterConfig, attach_transmission_adapter

TWO_PI = 2 * math.pi
PHYSICS_SUB_DT = 0.002 / 25       # the adapter's integration step in every run
CALIBRATION_SEED = 20261229        # one calibration per robot (per b), the same in every job


@dataclass
class MotorSensingConfig:
    name: str = "custom"
    period: float = 1e-3            # s between controller updates
    delay: float = 1e-3             # s from measurement to use (encoder and current alike)
    motor_res: float = TWO_PI / 2 ** 12 / 100   # rad at the joint: motor encoder behind a 100:1 gear
    motor_noise: float = 0.0        # rad, standard deviation per sample
    torque_noise: float = 0.5       # Nm at the joint, standard deviation of the measured motor torque
    torque_gain_err: float = 0.0    # measured torque = (1 + err) * applied torque
    inertia_err: float = 0.0        # nominal motor inertia = (1 + err) * true (before calibration)
    damping_err: float = 0.0        # nominal motor damping = (1 + err) * true (before calibration)
    observer_hz: float = 30.0       # observer poles (triple, real)
    contact_thr: float = 2.0        # Nm on the load estimate, plus contact_rel * |estimated net motor torque|
    contact_rel: float = 0.1        # covers model error: accelerating the motor shows up as a load
    contact_confirm: int = 2        # consecutive updates beyond the threshold, same sign
    link_model: str = "hold"        # between contacts: "hold" or "coast"
    use_contact: bool = True        # switch off and re-anchor on detected contact
    b_min: float = 0.02             # rad: identified gaps narrower than this are left alone
    guard: float = 0.0              # share of b_hat short of the estimated flank where the compensator stops
    vel_cutoff: float = 100.0       # Hz, low-pass on the differenced motor encoder (damping term), as in v0.5
    link_vel_skip: float = 5e-3     # s: at the start of a drag (an impact), motor velocity is not yet the link's

    def __post_init__(self):
        if self.contact_confirm < 1:
            raise ValueError("contact_confirm must be >= 1")
        if self.link_model not in ("hold", "coast"):
            raise ValueError("link_model must be 'hold' or 'coast'")
        if self.period <= 0 or self.observer_hz <= 0:
            raise ValueError("period and observer_hz must be > 0")
        if min(self.delay, self.motor_res, self.motor_noise, self.torque_noise, self.contact_thr, self.contact_rel) < 0:
            raise ValueError("sensing parameters must be >= 0")
        if min(1 + self.inertia_err, 1 + self.damping_err, 1 + self.torque_gain_err) <= 0:
            raise ValueError("model errors must be > -1")


# Hardware assumptions (not tuned on any result): encoders, rates and latency as in the v0.5
# presets; current sensing noisier and with a larger gain error in `poor`; nominal motor models
# 10-40% off (used only before calibration). Design settings (observer_hz, guard) were chosen on
# the scripted motion: 60 Hz with `good`; with `poor`'s noisier current 20 Hz was better than 40.
PRESETS = {
    "good": MotorSensingConfig(name="good", torque_noise=0.5, torque_gain_err=0.05,
                               inertia_err=0.10, damping_err=-0.20, observer_hz=60.0, guard=0.2),
    "poor": MotorSensingConfig(name="poor", period=2e-3, delay=4e-3, motor_res=TWO_PI / 2 ** 12 / 50,
                               torque_noise=1.5, torque_gain_err=0.10, inertia_err=0.25, damping_err=-0.40,
                               observer_hz=20.0, contact_thr=4.0, vel_cutoff=50.0, guard=0.2),
}
LOG_FIELDS = ["comp_motor", "comp_motor_link_model", "comp_motor_observer_hz", "comp_motor_contact_thr",
              "comp_motor_guard", "comp_motor_torque_noise", "comp_b_hat", "comp_b_hat_min", "comp_b_hat_max",
              "comp_motor_inertia_hat", "comp_motor_damping_hat"]


def _quantize(x, res):
    return x if res == 0 else res * np.round(x / res)


class _Observer:
    """Load-torque observer on the motor: states (position, velocity, load), triple pole at
    -2*pi*observer_hz, updated at the controller period (velocity by Euler, position by the
    trapezoid rule, so that a constant acceleration is not mistaken for a load), from quantized
    delayed position and measured torque, with the model errors of the sensing config."""

    def __init__(self, n, sense: MotorSensingConfig, cfg: TransmissionAdapterConfig, J=None, D=None):
        if J is None:
            J = np.broadcast_to(np.asarray(cfg.motor_inertia, dtype=np.float64), (n,)) * (1 + sense.inertia_err)
        if D is None:
            D = np.broadcast_to(np.asarray(cfg.motor_damping, dtype=np.float64), (n,)) * (1 + sense.damping_err)
        J, D = np.broadcast_to(np.asarray(J, dtype=np.float64), (n,)), np.broadcast_to(np.asarray(D, dtype=np.float64), (n,))
        w, a = TWO_PI * sense.observer_hz, D / J
        self.J, self.D, self.T = J, D, sense.period
        self.L1 = 3 * w - a
        self.L2 = 3 * w ** 2 - a * self.L1
        self.L3 = -J * w ** 3
        self.q = self.v = self.d = None

    def start(self, y):
        self.q, self.v, self.d = y.copy(), np.zeros_like(y), np.zeros_like(y)
        self.net = np.zeros_like(y)

    def update(self, y, u):
        e = y - self.q
        T = self.T
        self.net = u - self.d - self.D * self.v          # estimated torque accelerating the motor
        v = self.v + T * (self.net / self.J + self.L2 * e)
        q = self.q + T * (0.5 * (self.v + v) + self.L1 * e)
        self.d = self.d + T * self.L3 * e
        self.q, self.v = q, v


class _Sensors:
    """Delayed, noisy, quantized motor position and motor torque, at the controller rate."""

    def __init__(self, sense, rng, sub_dt):
        self.s, self.rng = sense, rng
        self.buf = collections.deque(maxlen=int(round(sense.delay / sub_dt)) + 1)

    def push(self, motor_pos, applied_torque):
        self.buf.append((motor_pos.copy(), applied_torque.copy()))

    def read(self):
        s = self.s
        motor, tau = self.buf[0]
        if s.motor_noise:
            motor = motor + self.rng.normal(0.0, s.motor_noise, motor.shape)
        tau = (1 + s.torque_gain_err) * tau
        if s.torque_noise:
            tau = tau + self.rng.normal(0.0, s.torque_noise, tau.shape)
        return _quantize(motor, s.motor_res), tau


def identify_motor(sense: MotorSensingConfig, n_joints=7, cfg: TransmissionAdapterConfig = None, rng=None,
                   excite_torque=3.0, excite_hz=4.0, excite_s=3.0, kp=20.0, sub_dt=PHYSICS_SUB_DT):
    """Bench identification of the motor's inertia and damping, uncoupled from the gearbox, on the
    run's sensors. Under a soft PD (kp, Nm/rad) the motor gets a square-wave torque; over windows
    of +/-25 controller periods, J * (v(t+) - v(t-)) + D * (q(t+) - q(t-)) = integral of the
    measured torque, with v from central differences of the encoder; J and D by least squares.
    Returns dict(inertia, damping), arrays over joints."""
    cfg = cfg or TransmissionAdapterConfig()
    rng = rng if rng is not None else np.random.default_rng(CALIBRATION_SEED)
    n, T = n_joints, sense.period
    J = np.broadcast_to(np.asarray(cfg.motor_inertia, dtype=np.float64), (n,))
    Dm = np.broadcast_to(np.asarray(cfg.motor_damping, dtype=np.float64), (n,))
    pos, vel, held = np.zeros(n), np.zeros(n), np.zeros(n)
    sensors = _Sensors(sense, rng, sub_dt)
    rec_y, rec_u = [], []
    t, next_update = 0.0, 0.0
    while t < excite_s:
        sensors.push(pos, held)
        if t >= next_update - 1e-12:
            y, u = sensors.read()
            rec_y.append(y.copy())
            rec_u.append(u.copy())                # torque applied over the period that ends now
            sq = 1.0 if math.sin(TWO_PI * excite_hz * t) >= 0 else -1.0
            held = -kp * y + excite_torque * sq
            next_update += T
        acc = (held - Dm * vel) / J
        vel = vel + acc * sub_dt
        pos = pos + vel * sub_dt
        t += sub_dt
    Y, U = np.array(rec_y), np.array(rec_u)
    m, w = 5, 25
    V = (Y[2 * m:] - Y[:-2 * m]) / (2 * m * T)           # velocity at sample index i + m
    cu = np.concatenate([np.zeros((1, n)), np.cumsum(U, axis=0) * T])   # cu[i]: torque integral up to sample i - 1
    ks = np.arange(w + m, len(Y) - w - m - 1)
    inertia, damping = np.zeros(n), np.zeros(n)
    for j in range(n):
        dv = V[ks + w - m, j] - V[ks - w - m, j]
        dq = Y[ks + w, j] - Y[ks - w, j]
        iu = cu[ks + w + 1, j] - cu[ks - w + 1, j]      # samples ks-w+1 .. ks+w: torque over (t_{ks-w}, t_{ks+w}]
        (inertia[j], damping[j]), *_ = np.linalg.lstsq(np.column_stack([dv, dq]), iu, rcond=None)
    return {"inertia": inertia, "damping": damping}


def identify_backlash(b, sense: MotorSensingConfig, n_joints=7, cfg: TransmissionAdapterConfig = None,
                      rng=None, motor=None, speed=0.1, kp=200.0, kd=40.0, max_torque=15.0, cycles=3,
                      fit_lo=2.0, fit_hi=8.0, sub_dt=PHYSICS_SUB_DT):
    """Locked-output calibration of the backlash width. Returns b_hat (rad, total), per joint.

    Each motor tracks a reference ramping at `speed` (rad/s) under a PD controller on the
    observer's estimates (motor model `motor` from identify_motor, else nominal). When the load
    estimate passes fit_hi in the direction of travel, the flank is the zero-load intercept of a
    line fitted to (measured position, load estimate) between fit_lo and fit_hi, and the ramp
    reverses. b_hat is the median over `cycles` back-and-forth cycles (the first contact on each
    side is discarded). The joint dynamics are the adapter's
    (degradation_injection.JointTorqueTransmissionAdapter) with the link fixed at 0."""
    cfg = cfg or TransmissionAdapterConfig()
    rng = rng if rng is not None else np.random.default_rng(CALIBRATION_SEED)
    n, T = n_joints, sense.period
    half = 0.5 * float(b)
    J = np.broadcast_to(np.asarray(cfg.motor_inertia, dtype=np.float64), (n,))
    Dm = np.broadcast_to(np.asarray(cfg.motor_damping, dtype=np.float64), (n,))
    pos, vel = np.zeros(n), np.zeros(n)
    sensors = _Sensors(sense, rng, sub_dt)
    obs = _Observer(n, sense, cfg, *((motor["inertia"], motor["damping"]) if motor else (None, None)))
    direction, ref, held = np.ones(n), np.zeros(n), np.zeros(n)
    flanks = [[[], []] for _ in range(n)]       # per joint: [+ flanks, - flanks]
    samples = [[] for _ in range(n)]
    t, next_update, started = 0.0, 0.0, False
    t_max = (2 * cycles + 2) * (b + 0.2) / speed + 5.0
    while t < t_max:
        delta = pos                               # link locked at 0
        tau_c = np.where(delta >= half, np.maximum(0.0, cfg.contact_stiffness * (delta - half) + cfg.contact_damping * vel),
                         np.where(delta <= -half, np.minimum(0.0, cfg.contact_stiffness * (delta + half) + cfg.contact_damping * vel), 0.0))
        sensors.push(pos, held)
        if t >= next_update - 1e-12:
            y, u = sensors.read()
            if not started:
                obs.start(y)
                started = True
            else:
                obs.update(y, u)
            load = direction * obs.d
            for j in range(n):
                if fit_lo <= load[j] <= fit_hi:
                    samples[j].append((y[j], obs.d[j]))
                if load[j] > fit_hi:
                    pts = np.array(samples[j]) if samples[j] else np.zeros((0, 2))
                    if len(pts) >= 3 and np.ptp(pts[:, 0]) > 0:
                        slope, icpt = np.polyfit(pts[:, 0], pts[:, 1], 1)
                        flank = -icpt / slope if slope != 0 else y[j]
                    else:
                        flank = y[j] - obs.d[j] / cfg.contact_stiffness
                    flanks[j][0 if direction[j] > 0 else 1].append(flank)
                    samples[j] = []
                    direction[j] = -direction[j]
                    ref[j] = obs.q[j]
            if all(len(f[0]) > cycles and len(f[1]) > cycles for f in flanks):
                break
            ref = ref + direction * speed * T
            held = np.clip(kp * (ref - obs.q) - kd * obs.v, -max_torque, max_torque)
            next_update += T
        acc = (held - tau_c - Dm * vel) / J
        vel = vel + acc * sub_dt
        pos = pos + vel * sub_dt
        t += sub_dt
    b_hat = np.full(n, np.nan)
    for j in range(n):
        p, m = flanks[j][0][1:], flanks[j][1][1:]
        k = min(len(p), len(m))
        if k:
            b_hat[j] = float(np.median(np.array(p[:k]) - np.array(m[:k])))
    return b_hat


class MotorOnlyCompensatedAdapter(CompensatedTransmissionAdapter):
    def __init__(self, n_joints, config=None, compensation: CompensationConfig = None,
                 sensing: MotorSensingConfig = None, model=None, rng=None):
        """model: the calibration, dict(b_hat, inertia, damping) as returned by calibrate()."""
        super().__init__(n_joints, config, compensation)
        self.sense = sensing or MotorSensingConfig()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.model = model
        self.b_hat = None if model is None else np.broadcast_to(np.asarray(model["b_hat"], dtype=np.float64), (n_joints,)).copy()

    def reset(self, link_pos):
        super().reset(link_pos)
        self._t = 0.0
        self._next_update = 0.0
        self._sensors = None
        self._obs = None
        self._held = np.zeros(self.n_joints)
        self._held_on = np.zeros(self.n_joints, dtype=bool)
        self._applied = np.zeros(self.n_joints)
        self._run = np.zeros(self.n_joints, dtype=int)
        self._last_raw = np.zeros(self.n_joints)
        self._link_hat = None
        self._link_vel_hat = np.zeros(self.n_joints)
        self._w_hat = np.zeros(self.n_joints)
        self._prev_y = None
        self._dragging = np.zeros(self.n_joints, dtype=bool)
        self._drag_t = np.zeros(self.n_joints)
        self._vsum = np.zeros(self.n_joints)
        self._vn = np.zeros(self.n_joints, dtype=int)

    def margin(self):
        s = self.sense
        return 2 * s.motor_res + 3 * s.motor_noise

    def _track(self, y):
        """Gap estimate from the motor side. Returns (delta_hat, v_link_hat, contact), contact in
        {-1, 0, +1}: a flank detected as loaded."""
        s, obs = self.sense, self._obs
        half_hat = 0.5 * np.nan_to_num(self.b_hat)
        thr = s.contact_thr + s.contact_rel * np.abs(obs.net)
        raw = np.where(obs.d > thr, 1.0, np.where(obs.d < -thr, -1.0, 0.0))
        self._run = np.where((raw != 0) & (raw == self._last_raw), self._run + 1, (raw != 0).astype(int))
        self._last_raw = raw
        contact = np.where(self._run >= s.contact_confirm, raw, 0.0) if s.use_contact else np.zeros(self.n_joints)
        if s.link_model == "coast":
            self._link_hat = self._link_hat + np.where(self._dragging, 0.0, self._link_vel_hat) * s.period
        self._link_hat = np.where(contact != 0, y - contact * half_hat, self._link_hat)
        over, under = y - self._link_hat > half_hat, y - self._link_hat < -half_hat
        self._link_hat = np.where(over, y - half_hat, np.where(under, y + half_hat, self._link_hat))
        # While the motor drags the link (estimated at a flank, or a loaded flank detected), the
        # link moves with the motor: its velocity is the motor's mean over the drag, from
        # link_vel_skip after the drag starts (an impact) on. Frozen in the gap.
        dragging = (contact != 0) | over | under
        onset = dragging & ~self._dragging
        self._drag_t = np.where(onset, 0.0, self._drag_t + s.period)
        self._vsum = np.where(onset, 0.0, self._vsum)
        self._vn = np.where(onset, 0, self._vn)
        take = dragging & (self._drag_t >= s.link_vel_skip)
        self._vsum = np.where(take, self._vsum + self._w_hat, self._vsum)
        self._vn = np.where(take, self._vn + 1, self._vn)
        self._link_vel_hat = np.where(take, self._vsum / np.maximum(self._vn, 1), self._link_vel_hat)
        self._dragging = dragging
        v_link = self._link_vel_hat if s.link_model == "coast" else np.zeros(self.n_joints)
        return y - self._link_hat, v_link, contact

    def step(self, commanded_motor_torque, link_pos, link_vel, backlash_rad, dt, n_substeps=1):
        comp, s = self.comp, self.sense
        if comp.mode == "none":
            return super().step(commanded_motor_torque, link_pos, link_vel, backlash_rad, dt, n_substeps)
        if self.motor_pos is None:
            raise RuntimeError("call reset(link_pos=...) first")
        if self.b_hat is None:
            raise RuntimeError("no calibration: pass model=calibrate(b, sensing)")

        tau_cmd = np.asarray(commanded_motor_torque, dtype=np.float64)
        q = np.asarray(link_pos, dtype=np.float64)
        qd = np.asarray(link_vel, dtype=np.float64)
        half = 0.5 * np.broadcast_to(np.asarray(backlash_rad, dtype=np.float64), q.shape)
        if np.all(half < 1e-12):
            return super().step(tau_cmd, q, qd, backlash_rad, dt, n_substeps)

        cfg = self.cfg
        sub_dt = dt / n_substeps
        if self._sensors is None:
            self._sensors = _Sensors(s, self.rng, sub_dt)
            self._obs = _Observer(self.n_joints, s, cfg, self.model.get("inertia"), self.model.get("damping"))
        half_hat = 0.5 * np.nan_to_num(self.b_hat)
        side = np.where(np.abs(tau_cmd) > comp.torque_deadband, np.sign(tau_cmd), 0.0)
        usable = (2 * half_hat >= s.b_min) & (half_hat > 2 * self.margin())

        tau_transmitted = np.zeros_like(tau_cmd)
        active = 0
        for _ in range(n_substeps):
            delta = self.motor_pos - q
            rel_vel = self.motor_vel - qd
            self._sensors.push(self.motor_pos, self._applied)

            newly_positive = delta >= half
            newly_negative = delta <= -half
            self.contact_state = np.where(newly_positive, ContactState.POSITIVE_CONTACT,
                                          np.where(newly_negative, ContactState.NEGATIVE_CONTACT,
                                                   ContactState.FREE)).astype(np.int8)
            tau_pos_flank = cfg.contact_stiffness * (delta - half) + cfg.contact_damping * rel_vel
            tau_neg_flank = cfg.contact_stiffness * (delta + half) + cfg.contact_damping * rel_vel
            tau_this_step = np.zeros_like(tau_cmd)
            tau_this_step[newly_positive] = np.maximum(0.0, tau_pos_flank[newly_positive])
            tau_this_step[newly_negative] = np.minimum(0.0, tau_neg_flank[newly_negative])

            if self._t >= self._next_update - 1e-12:
                y, u = self._sensors.read()
                if self._link_hat is None:
                    self._obs.start(y)
                    self._link_hat = y.copy()           # unknown at start: assume mid-gap
                else:
                    self._obs.update(y, u)
                if self._prev_y is not None:      # the observer's velocity lags too much for the damping term
                    alpha = 1.0 - math.exp(-TWO_PI * s.vel_cutoff * s.period)
                    self._w_hat += alpha * ((y - self._prev_y) / s.period - self._w_hat)
                self._prev_y = y
                delta_hat, v_link, contact = self._track(y)
                # As v0.3c: on while the command has a side, the joint is not (detected) in contact,
                # and the estimate says the motor has not reached the flank on that side.
                target = half_hat - s.guard * np.nan_to_num(self.b_hat)
                on = (side != 0) & usable & (contact == 0) & (side * delta_hat < target - self.margin())
                v = comp.stiffness * (side * target - delta_hat) - comp.damping * (self._w_hat - v_link)
                self._held = np.where(on, np.clip(v, -comp.max_torque, comp.max_torque), 0.0)
                self._held_on = on
                self._next_update += s.period
            active += int(self._held_on.sum())

            self._applied = tau_cmd + self._held
            motor_acc = (self._applied - tau_this_step - cfg.motor_damping * self.motor_vel) / cfg.motor_inertia
            self.motor_vel = self.motor_vel + motor_acc * sub_dt
            self.motor_pos = self.motor_pos + self.motor_vel * sub_dt
            tau_transmitted = tau_this_step
            self._t += sub_dt

        return tau_transmitted, {
            "motor_pos": self.motor_pos.copy(),
            "motor_vel": self.motor_vel.copy(),
            "link_pos": q.copy(),
            "relative_displacement": self.motor_pos - q,
            "transmitted_torque": tau_transmitted.copy(),
            "contact_state": self.contact_state.copy(),
            "comp_torque": self._held.copy(),
            "comp_active_frac": active / (n_substeps * self.n_joints),
        }


_CALIBRATIONS = {}


def calibrate(b, sense: MotorSensingConfig, n_joints=7, cfg=None):
    """The calibration of a robot whose backlash is b: motor bench identification, then the
    locked-output sweep. Fixed seeds, so every job with this b and these sensors gets the same
    calibration (one robot, calibrated once). Returns dict(b_hat, inertia, damping)."""
    key = (float(b), tuple(sorted(asdict(sense).items())), n_joints, repr(cfg))
    if key not in _CALIBRATIONS:
        motor = identify_motor(sense, n_joints, cfg, rng=np.random.default_rng([CALIBRATION_SEED, 0]))
        rng = np.random.default_rng([CALIBRATION_SEED, 1 + int(round(float(b) * 1e6))])
        b_hat = identify_backlash(b, sense, n_joints, cfg, rng=rng, motor=motor)
        _CALIBRATIONS[key] = {"b_hat": b_hat, **motor}
    return {k: v.copy() for k, v in _CALIBRATIONS[key].items()}


class MotorOnlyCompensatedEnvWrapper(CompensatedTransmissionEnvWrapper):
    """Calibrates once, on the first attach, for the robot's joint count and the job's b (a robot
    calibrated before use), then compensates from the motor side. Logs the sensing settings and
    the calibration."""

    def __init__(self, env, backlash_rad_fn, compensation: CompensationConfig, sensing: MotorSensingConfig, **kwargs):
        extra = dict(kwargs.pop("extra_log_fields", None) or {})
        extra.update({k: "" for k in LOG_FIELDS})
        super().__init__(env, backlash_rad_fn, compensation=compensation, extra_log_fields=extra, **kwargs)
        self.sensing = sensing
        self.model = None

    def _attach_to_current_robot(self):
        if self._detach is not None:
            self._detach()
        robot = self.env.unwrapped._env.robots[0]
        n_arm_joints = len(robot._ref_joint_pos_indexes)
        if self.model is None:
            s = self.sensing
            self.model = calibrate(float(np.max(self.backlash_rad_fn())), s, n_arm_joints, self.config)
            b_hat = np.nan_to_num(self.model["b_hat"])
            self.extra_log_fields.update({
                "comp_motor": s.name, "comp_motor_link_model": s.link_model, "comp_motor_observer_hz": s.observer_hz,
                "comp_motor_contact_thr": s.contact_thr, "comp_motor_guard": s.guard,
                "comp_motor_torque_noise": s.torque_noise, "comp_b_hat": float(np.mean(b_hat)),
                "comp_b_hat_min": float(np.min(b_hat)), "comp_b_hat_max": float(np.max(b_hat)),
                "comp_motor_inertia_hat": float(np.mean(self.model["inertia"])),
                "comp_motor_damping_hat": float(np.mean(self.model["damping"]))})
        # Seeded from the rollout's global RNG state without drawing from it, as in v0.5.
        self._n_attach = getattr(self, "_n_attach", 0) + 1
        rng = np.random.default_rng(np.random.get_state()[1][:4].tolist() + [self._n_attach])
        self.adapter = MotorOnlyCompensatedAdapter(n_arm_joints, self.config, self.compensation, self.sensing,
                                                   self.model, rng)
        self._detach = attach_transmission_adapter(
            robot, self.adapter, backlash_rad_fn=self.backlash_rad_fn, n_substeps=self.n_substeps)


def transmission_wrapper_from_env(env, backlash_rad_fn, **kwargs):
    """The v0.5 factory, plus LIBERO_COMP_MOTOR (good or poor) with LIBERO_COMPENSATION=gap_pd."""
    preset = os.environ.get("LIBERO_COMP_MOTOR")
    if not preset:
        return compensation_sensing.transmission_wrapper_from_env(env, backlash_rad_fn, **kwargs)
    if preset not in PRESETS:
        raise ValueError(f"LIBERO_COMP_MOTOR must be one of {sorted(PRESETS)}, got {preset!r}")
    if (os.environ.get("LIBERO_COMPENSATION") != "gap_pd" or os.environ.get("LIBERO_MONITOR_JSON")
            or os.environ.get("LIBERO_COMP_SENSING")):
        raise ValueError("LIBERO_COMP_MOTOR needs LIBERO_COMPENSATION=gap_pd, no monitor and no LIBERO_COMP_SENSING")
    return MotorOnlyCompensatedEnvWrapper(env, backlash_rad_fn, compensation=compensation_sensing.compensation_from_env(),
                                          sensing=PRESETS[preset], **kwargs)


def wrap_from_env(env):
    """Like compensation_sensing.wrap_from_env, through the factory above."""
    if os.environ.get("LIBERO_JOINT_TRANSMISSION", "0") != "1":
        return env
    backlash_rad = float(os.environ.get("LIBERO_BACKLASH_RAD", "0.0"))
    extra = {}
    nas = os.environ.get("LIBERO_EXTRA_LOG_N_ACTION_STEPS")
    if nas is not None:
        extra["n_action_steps"] = int(nas)
    return transmission_wrapper_from_env(
        env, lambda: backlash_rad,
        diagnostic_log_path=os.environ.get("LIBERO_DIAGNOSTIC_LOG"),
        extra_log_fields=extra,
        trajectory_save_dir=os.environ.get("LIBERO_TRAJECTORY_SAVE_DIR"),
        trajectory_save_prefix=os.environ.get("LIBERO_TRAJECTORY_SAVE_PREFIX", "episode"),
    )


def config_dict(s: MotorSensingConfig):
    return asdict(s)


__all__ = ["MotorSensingConfig", "PRESETS", "identify_motor", "identify_backlash", "calibrate", "MotorOnlyCompensatedAdapter",
           "MotorOnlyCompensatedEnvWrapper", "transmission_wrapper_from_env", "wrap_from_env", "replace"]
