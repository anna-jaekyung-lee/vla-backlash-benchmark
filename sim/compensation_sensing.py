"""v0.5 step 1: the v0.3c compensator with realistic sensing.

The v0.3c compensator (sim/compensation.py) reads the motor and link positions and velocities of
the simulation exactly, every 0.08 ms. A real controller reads encoders with finite resolution and
noise, after a delay, at a fixed rate, and has to estimate velocity by differentiating positions.
SensedCompensatedAdapter adds those limits and nothing else: the physics, the gains and the
control law are those of v0.3c.

At each controller update (every `period` seconds) it takes the motor and link positions from
`delay` seconds earlier, adds Gaussian noise, quantizes them to the encoder resolution, and forms
the measured gap delta_hat = motor - link. The compensator is on when the command has a side
(|tau_cmd| above the deadband) and the measured gap says the joint is inside the assumed gap; then

    tau_comp = K * (side * b_assumed / 2 - delta_hat) - D * v_hat,   |tau_comp| <= tau_max

held constant until the next update. Gains are v0.3c's. Two laws:

- `v03c`: v0.3c's law on measured values. v_hat is the differenced gap, low-pass filtered at
  `vel_cutoff`; on when |delta_hat| < b_assumed / 2. With no noise, delay or quantization, an update
  on every substep and the true velocity (`velocity="true"`), the output equals v0.3c's bit for bit
  (tested). With realistic sensing the differenced gap is noisy, and the damping term turns that
  noise into torque: on a scripted motion it added path error even at b = 1e-4.
- `robust` (the presets): v_hat = motor velocity (from the fine motor encoder, filtered at
  `vel_cutoff`) minus link velocity (from the coarse output encoder, filtered at `link_vel_cutoff`);
  on only when |delta_hat| < b_assumed / 2 - margin, where the margin covers the sensors'
  quantization and noise; off altogether when the gap is under twice the margin. Chosen over `v03c`
  and a motor-velocity-only variant on the scripted motion of sim/scripts/check_compensation_sensing.py,
  before any policy was run with it.

sim/compensation.py, sim/monitor_intervention.py and sim/degradation_injection.py are unchanged:
their hashes are part of the v0.3c and v0.4 pre-registrations. Configuration is by environment
variable, through transmission_wrapper_from_env / wrap_from_env below, which fall back to the
v0.4 factory when LIBERO_COMP_SENSING is unset.
"""
import collections
import math
import os
from dataclasses import asdict, dataclass, replace

import numpy as np

import monitor_intervention
from compensation import (CompensatedTransmissionAdapter, CompensatedTransmissionEnvWrapper,
                          CompensationConfig)
from degradation_injection import ContactState, attach_transmission_adapter

TWO_PI = 2 * math.pi


@dataclass
class SensingConfig:
    name: str = "custom"
    period: float = 1e-3          # s between controller updates (None: every substep)
    delay: float = 1e-3           # s from measurement to use
    link_res: float = TWO_PI / 2 ** 14     # rad, output (link-side) encoder
    motor_res: float = TWO_PI / 2 ** 12 / 100   # rad at the joint: motor encoder behind a 100:1 gear
    link_noise: float = 2e-4      # rad, standard deviation per sample
    motor_noise: float = 0.0
    vel_cutoff: float = 100.0     # Hz, low-pass on the differenced gap (law "v03c") or motor position ("robust")
    velocity: str = "diff"        # "diff" (estimated) or "true" (simulation, for the equivalence test)
    law: str = "v03c"             # control law; see SensedCompensatedAdapter
    link_vel_cutoff: float = 10.0  # Hz, low-pass on the differenced link position (law "robust")

    def __post_init__(self):
        if self.law not in ("v03c", "robust", "robust_motor"):
            raise ValueError("law must be 'v03c', 'robust' or 'robust_motor'")
        if self.velocity not in ("diff", "true"):
            raise ValueError("velocity must be 'diff' or 'true'")
        if self.period is not None and self.period <= 0:
            raise ValueError("period must be > 0 or None")
        if min(self.delay, self.link_res, self.motor_res, self.link_noise, self.motor_noise) < 0:
            raise ValueError("sensing parameters must be >= 0")
        if self.velocity == "diff" and self.vel_cutoff <= 0:
            raise ValueError("vel_cutoff must be > 0")


# Two fixed assumptions about the hardware, not tuned on any result.
#  good: 1 kHz control, 1 ms latency, 14-bit output encoder, 12-bit motor encoder behind 100:1
#  poor: 500 Hz control, 4 ms latency, 12-bit output encoder, 12-bit motor encoder behind 50:1
PRESETS = {
    "good": SensingConfig(name="good", law="robust"),
    "poor": SensingConfig(name="poor", period=2e-3, delay=4e-3, link_res=TWO_PI / 2 ** 12,
                          motor_res=TWO_PI / 2 ** 12 / 50, link_noise=1e-3, vel_cutoff=50.0, law="robust"),
}
LOG_FIELDS = ["comp_sensing", "comp_sense_law", "comp_sense_period", "comp_sense_delay", "comp_sense_link_res",
              "comp_sense_link_noise", "comp_sense_vel_cutoff"]


def _quantize(x, res):
    return x if res == 0 else res * np.round(x / res)


class SensedCompensatedAdapter(CompensatedTransmissionAdapter):
    def __init__(self, n_joints, config=None, compensation: CompensationConfig = None,
                 sensing: SensingConfig = None, rng=None):
        super().__init__(n_joints, config, compensation)
        self.sense = sensing or SensingConfig()
        self.rng = rng if rng is not None else np.random.default_rng()

    def reset(self, link_pos):
        super().reset(link_pos)
        self._t = 0.0
        self._next_update = 0.0
        self._buf = None
        self._prev_delta_hat = None
        self._v_hat = np.zeros(self.n_joints)
        self._prev_motor = self._prev_link = None
        self._w_hat = np.zeros(self.n_joints)
        self._l_hat = np.zeros(self.n_joints)
        self._held = np.zeros(self.n_joints)
        self._held_on = np.zeros(self.n_joints, dtype=bool)

    def _measure(self, sub_dt):
        """Delayed, noisy, quantized motor and link positions."""
        s = self.sense
        motor, link = self._buf[0]
        if s.motor_noise:
            motor = motor + self.rng.normal(0.0, s.motor_noise, motor.shape)
        if s.link_noise:
            link = link + self.rng.normal(0.0, s.link_noise, link.shape)
        return _quantize(motor, s.motor_res), _quantize(link, s.link_res)

    def margin(self):
        s = self.sense
        return 2 * s.link_res + 3 * s.link_noise + 2 * s.motor_res + 3 * s.motor_noise

    def step(self, commanded_motor_torque, link_pos, link_vel, backlash_rad, dt, n_substeps=1):
        comp, s = self.comp, self.sense
        if comp.mode == "none":
            return super().step(commanded_motor_torque, link_pos, link_vel, backlash_rad, dt, n_substeps)
        if self.motor_pos is None:
            raise RuntimeError("call reset(link_pos=...) first")

        tau_cmd = np.asarray(commanded_motor_torque, dtype=np.float64)
        q = np.asarray(link_pos, dtype=np.float64)
        qd = np.asarray(link_vel, dtype=np.float64)
        half = 0.5 * np.broadcast_to(np.asarray(backlash_rad, dtype=np.float64), q.shape)
        if np.all(half < 1e-12):
            return super().step(tau_cmd, q, qd, backlash_rad, dt, n_substeps)

        cfg = self.cfg
        sub_dt = dt / n_substeps
        if self._buf is None:
            self._buf = collections.deque(maxlen=int(round(s.delay / sub_dt)) + 1)
        half_assumed = comp.backlash_scale * half
        side = np.where(np.abs(tau_cmd) > comp.torque_deadband, np.sign(tau_cmd), 0.0)
        period = sub_dt if s.period is None else s.period
        alpha = 1.0 - math.exp(-TWO_PI * s.vel_cutoff * period) if s.velocity == "diff" else None
        alpha_l = 1.0 - math.exp(-TWO_PI * s.link_vel_cutoff * period)
        margin = self.margin() if s.law != "v03c" else 0.0
        usable = half_assumed > 2 * margin      # gap too small for the sensors: leave it alone

        tau_transmitted = np.zeros_like(tau_cmd)
        active = 0
        for _ in range(n_substeps):
            delta = self.motor_pos - q
            rel_vel = self.motor_vel - qd
            self._buf.append((self.motor_pos.copy(), q.copy()))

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
                motor_hat, link_hat = self._measure(sub_dt)
                delta_hat = motor_hat - link_hat
                if s.velocity == "true":
                    v_hat = rel_vel
                elif s.law == "v03c":
                    if self._prev_delta_hat is not None:
                        raw = (delta_hat - self._prev_delta_hat) / period
                        self._v_hat = self._v_hat + alpha * (raw - self._v_hat)
                    v_hat = self._v_hat
                else:
                    if self._prev_motor is not None:
                        self._w_hat += alpha * ((motor_hat - self._prev_motor) / period - self._w_hat)
                        self._l_hat += alpha_l * ((link_hat - self._prev_link) / period - self._l_hat)
                    v_hat = self._w_hat - (self._l_hat if s.law == "robust" else 0.0)
                self._prev_delta_hat, self._prev_motor, self._prev_link = delta_hat, motor_hat, link_hat
                on = (side != 0) & (np.abs(delta_hat) < half_assumed - margin) & usable
                u = comp.stiffness * (side * half_assumed - delta_hat) - comp.damping * v_hat
                self._held = np.where(on, np.clip(u, -comp.max_torque, comp.max_torque), 0.0)
                self._held_on = on
                self._next_update += period
            active += int(self._held_on.sum())

            motor_acc = (tau_cmd + self._held - tau_this_step - cfg.motor_damping * self.motor_vel) / cfg.motor_inertia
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


class SensedCompensatedEnvWrapper(CompensatedTransmissionEnvWrapper):
    def __init__(self, env, backlash_rad_fn, compensation: CompensationConfig, sensing: SensingConfig, **kwargs):
        extra = dict(kwargs.pop("extra_log_fields", None) or {})
        extra.update({"comp_sensing": sensing.name, "comp_sense_law": sensing.law, "comp_sense_period": sensing.period,
                      "comp_sense_delay": sensing.delay, "comp_sense_link_res": sensing.link_res,
                      "comp_sense_link_noise": sensing.link_noise, "comp_sense_vel_cutoff": sensing.vel_cutoff})
        super().__init__(env, backlash_rad_fn, compensation=compensation, extra_log_fields=extra, **kwargs)
        self.sensing = sensing

    def _attach_to_current_robot(self):
        if self._detach is not None:
            self._detach()
        robot = self.env.unwrapped._env.robots[0]
        n_arm_joints = len(robot._ref_joint_pos_indexes)
        # Seeded from the rollout's global RNG state without drawing from it, so that resets and
        # initial states are the same as in arms without sensing.
        self._n_attach = getattr(self, "_n_attach", 0) + 1
        rng = np.random.default_rng(np.random.get_state()[1][:4].tolist() + [self._n_attach])
        self.adapter = SensedCompensatedAdapter(n_arm_joints, self.config, self.compensation, self.sensing, rng)
        self._detach = attach_transmission_adapter(
            robot, self.adapter, backlash_rad_fn=self.backlash_rad_fn, n_substeps=self.n_substeps)


def transmission_wrapper_from_env(env, backlash_rad_fn, **kwargs):
    """The v0.4 factory, plus LIBERO_COMP_SENSING (good or poor) with LIBERO_COMPENSATION=gap_pd."""
    preset = os.environ.get("LIBERO_COMP_SENSING")
    if not preset:
        return monitor_intervention.transmission_wrapper_from_env(env, backlash_rad_fn, **kwargs)
    if preset not in PRESETS:
        raise ValueError(f"LIBERO_COMP_SENSING must be one of {sorted(PRESETS)}, got {preset!r}")
    if os.environ.get("LIBERO_COMPENSATION") != "gap_pd" or os.environ.get("LIBERO_MONITOR_JSON"):
        raise ValueError("LIBERO_COMP_SENSING needs LIBERO_COMPENSATION=gap_pd and no monitor")
    return SensedCompensatedEnvWrapper(env, backlash_rad_fn, compensation=compensation_from_env(),
                                       sensing=PRESETS[preset], **kwargs)


def compensation_from_env():
    """The gap_pd settings exactly as monitor_intervention.transmission_wrapper_from_env reads them."""
    default = CompensationConfig(mode="gap_pd")

    def num(name, value):
        v = os.environ.get(name)
        return value if v in (None, "") else float(v)

    return CompensationConfig(mode="gap_pd",
                              stiffness=num("LIBERO_COMP_STIFFNESS", default.stiffness),
                              damping=num("LIBERO_COMP_DAMPING", default.damping),
                              max_torque=num("LIBERO_COMP_MAX_TORQUE", default.max_torque),
                              torque_deadband=num("LIBERO_COMP_DEADBAND", default.torque_deadband),
                              backlash_scale=num("LIBERO_COMP_BACKLASH_SCALE", default.backlash_scale))


def wrap_from_env(env):
    """Like monitor_intervention.wrap_from_env, through the factory above."""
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


def config_dict(s: SensingConfig):
    return asdict(s)


__all__ = ["SensingConfig", "PRESETS", "SensedCompensatedAdapter", "SensedCompensatedEnvWrapper",
           "transmission_wrapper_from_env", "wrap_from_env", "replace"]
