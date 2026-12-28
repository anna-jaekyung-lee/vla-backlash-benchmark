"""v0.3c: backlash compensation inside the transmission, below the policy.

The v0.3b pilot changed the policy's commands from outside (slowing or smoothing the arm) and
made things worse: GR00T acts in closed loop and reacts to an arm that does not do what it was
told. Compensation works the other way round. It acts on the motor, inside the transmission, so
that the link follows the commanded torque more closely and the policy sees an arm that behaves
as commanded.

`gap_pd` (needs motor- and link-side position, and the backlash width b): while a joint is in the
gap (no flank in contact) and the commanded torque is not near zero, add a motor torque that
drives the motor towards the flank on the side of the commanded torque,

    tau_comp = K * (sign(tau_cmd) * b/2 - delta) - D * (motor_vel - link_vel),   |tau_comp| <= tau_max

where delta = motor_pos - link_pos. It is zero in contact, so it only shortens the time spent
crossing the gap after a reversal. With K = D = 0 the adapter is the v0.2 adapter exactly (tested).
A motor-encoder-only variant, which has to estimate delta, would follow if this one helps.

The default gains were chosen on a scripted robosuite motion with no policy and no task outcome
(sim/scripts/check_compensation.py): higher gains overshoot into the flank and make the path
worse, and a torque deadband of 1 Nm stops the compensator chattering between flanks on joints
whose commanded torque hovers around zero.

degradation_injection.py is not modified. CompensatedTransmissionAdapter repeats the v0.2
integration loop with the extra torque; sim/tests/test_compensation.py checks that it matches
JointTorqueTransmissionAdapter bit for bit when the compensation is off.
"""
from dataclasses import asdict, dataclass

import numpy as np

from degradation_injection import (ContactState, JointTorqueTransmissionAdapter,
                                   TransmissionEnvWrapper, attach_transmission_adapter)

MODES = ("none", "gap_pd")
LOG_FIELDS = ["compensation", "comp_stiffness", "comp_damping", "comp_max_torque",
              "comp_backlash_scale", "comp_mean_abs_torque", "comp_active_frac"]


@dataclass
class CompensationConfig:
    mode: str = "gap_pd"
    stiffness: float = 1.0e3      # Nm/rad, on the motor (inertia 1.0 in the v0.2 config)
    damping: float = 60.0         # Nm s/rad
    max_torque: float = 50.0      # Nm, cap on the added torque
    torque_deadband: float = 1.0  # Nm: below this |tau_cmd| there is no side to close towards
    backlash_scale: float = 1.0   # b assumed by the compensator / true b (0.7 or 1.3 = 30% error)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"compensation mode must be one of {MODES}, got {self.mode!r}")
        if min(self.stiffness, self.damping, self.max_torque, self.torque_deadband) < 0:
            raise ValueError("compensation gains and limits must be >= 0")
        if self.backlash_scale <= 0:
            raise ValueError("backlash_scale must be > 0")


class CompensatedTransmissionAdapter(JointTorqueTransmissionAdapter):
    def __init__(self, n_joints, config=None, compensation: CompensationConfig = None):
        super().__init__(n_joints, config)
        self.comp = compensation or CompensationConfig(mode="none")

    def step(self, commanded_motor_torque, link_pos, link_vel, backlash_rad, dt, n_substeps=1):
        if self.comp.mode == "none":
            tau, diag = super().step(commanded_motor_torque, link_pos, link_vel, backlash_rad, dt, n_substeps)
            diag["comp_torque"] = np.zeros(self.n_joints)
            diag["comp_active_frac"] = 0.0
            return tau, diag
        if self.motor_pos is None:
            raise RuntimeError("call reset(link_pos=...) first")

        tau_cmd = np.asarray(commanded_motor_torque, dtype=np.float64)
        q = np.asarray(link_pos, dtype=np.float64)
        qd = np.asarray(link_vel, dtype=np.float64)
        half = 0.5 * np.broadcast_to(np.asarray(backlash_rad, dtype=np.float64), q.shape)

        if np.all(half < 1e-12):            # same bypass as the v0.2 adapter
            tau, diag = super().step(tau_cmd, q, qd, backlash_rad, dt, n_substeps)
            diag["comp_torque"] = np.zeros(self.n_joints)
            diag["comp_active_frac"] = 0.0
            return tau, diag

        cfg, comp = self.cfg, self.comp
        half_assumed = comp.backlash_scale * half     # the compensator's belief; contact uses the true half
        side = np.where(np.abs(tau_cmd) > comp.torque_deadband, np.sign(tau_cmd), 0.0)
        sub_dt = dt / n_substeps
        tau_transmitted = np.zeros_like(tau_cmd)
        tau_comp = np.zeros_like(tau_cmd)
        active = 0
        for _ in range(n_substeps):
            delta = self.motor_pos - q
            rel_vel = self.motor_vel - qd

            newly_positive = delta >= half
            newly_negative = delta <= -half
            still_in_gap = (~newly_positive) & (~newly_negative)
            self.contact_state = np.where(newly_positive, ContactState.POSITIVE_CONTACT, self.contact_state)
            self.contact_state = np.where(newly_negative, ContactState.NEGATIVE_CONTACT, self.contact_state)
            self.contact_state = np.where(still_in_gap, ContactState.FREE, self.contact_state)

            tau_pos_flank = cfg.contact_stiffness * (delta - half) + cfg.contact_damping * rel_vel
            tau_neg_flank = cfg.contact_stiffness * (delta + half) + cfg.contact_damping * rel_vel
            tau_this_step = np.zeros_like(tau_cmd)
            is_pos = self.contact_state == ContactState.POSITIVE_CONTACT
            is_neg = self.contact_state == ContactState.NEGATIVE_CONTACT
            tau_this_step[is_pos] = np.maximum(0.0, tau_pos_flank[is_pos])
            tau_this_step[is_neg] = np.minimum(0.0, tau_neg_flank[is_neg])

            # Off once the motor has passed the assumed flank: otherwise a compensator that
            # underestimates b holds the motor inside the gap and the joint transmits nothing.
            # With the true b this never applies (past the flank the joint is in contact).
            on = ((self.contact_state == ContactState.FREE) & (side != 0)
                  & (side * delta < half_assumed))
            tau_comp = np.where(on, comp.stiffness * (side * half_assumed - delta) - comp.damping * rel_vel, 0.0)
            tau_comp = np.clip(tau_comp, -comp.max_torque, comp.max_torque)
            active += int(on.sum())

            motor_acc = (tau_cmd + tau_comp - tau_this_step - cfg.motor_damping * self.motor_vel) / cfg.motor_inertia
            self.motor_vel = self.motor_vel + motor_acc * sub_dt
            self.motor_pos = self.motor_pos + self.motor_vel * sub_dt
            tau_transmitted = tau_this_step

        diagnostics = {
            "motor_pos": self.motor_pos.copy(),
            "motor_vel": self.motor_vel.copy(),
            "link_pos": q.copy(),
            "relative_displacement": self.motor_pos - q,
            "transmitted_torque": tau_transmitted.copy(),
            "contact_state": self.contact_state.copy(),
            "comp_torque": tau_comp.copy(),
            "comp_active_frac": active / (n_substeps * self.n_joints),
        }
        return tau_transmitted, diagnostics


class CompensatedTransmissionEnvWrapper(TransmissionEnvWrapper):
    """TransmissionEnvWrapper whose adapter compensates backlash. Logs the settings and, per
    episode, the mean |added torque| and the share of (substep, joint) pairs where it was on."""

    def __init__(self, env, backlash_rad_fn, compensation: CompensationConfig, **kwargs):
        extra = dict(kwargs.pop("extra_log_fields", None) or {})
        extra.update({k: "" for k in LOG_FIELDS})
        super().__init__(env, backlash_rad_fn, extra_log_fields=extra, **kwargs)
        self.compensation = compensation

    def _attach_to_current_robot(self):
        if self._detach is not None:
            self._detach()
        robot = self.env.unwrapped._env.robots[0]
        n_arm_joints = len(robot._ref_joint_pos_indexes)
        self.adapter = CompensatedTransmissionAdapter(n_arm_joints, self.config, self.compensation)
        self._detach = attach_transmission_adapter(
            robot, self.adapter, backlash_rad_fn=self.backlash_rad_fn, n_substeps=self.n_substeps)

    def reset(self, **kwargs):
        buf = self._episode_diag_buffer
        if buf:
            c = self.compensation
            self.extra_log_fields.update({
                "compensation": c.mode, "comp_stiffness": c.stiffness, "comp_damping": c.damping,
                "comp_max_torque": c.max_torque, "comp_backlash_scale": c.backlash_scale,
                "comp_mean_abs_torque": float(np.mean([np.mean(np.abs(d.get("comp_torque", 0.0))) for d in buf])),
                "comp_active_frac": float(np.mean([d.get("comp_active_frac", 0.0) for d in buf])),
            })
        return super().reset(**kwargs)


def config_dict(c: CompensationConfig):
    return asdict(c)
