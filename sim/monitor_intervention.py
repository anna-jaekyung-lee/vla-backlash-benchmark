"""v0.3: an early-failure monitor that runs inside the rollout, and a randomized intervention.

The monitor is a frozen logistic regression (written by analysis/v03_fit_monitor.py) on statistics
of the first `decision_step` control steps. Two are available in each frozen file:
  M_G   four generic motion statistics: what any robot logs (the default here)
  M_GS  M_G plus four transmission statistics. One of them, the mean motor-link displacement,
        tracks the imposed backlash almost exactly and needs encoders on both sides of the gear.
Neither takes the backlash level as an input. At the decision step the monitor computes
the episode's failure risk and a flag (risk >= frozen threshold). Independently of the flag, the
episode is assigned to treatment with probability `treat_prob`. Treated episodes get the
intervention for the rest of the episode; untreated ones run unchanged. Because treatment is
randomized within flagged and within unflagged episodes, one collection estimates the effect of
the intervention in both groups, and from those the value of intervening only on flagged
episodes, at random, or never.

degradation_injection.py is not modified: MonitoredTransmissionEnvWrapper subclasses
TransmissionEnvWrapper, and the online features are recomputed here from the same per-step
buffer. sim/tests/test_monitor_intervention.py checks that they equal the prefix columns the base
wrapper logs, so every logged episode can be re-scored offline and compared with `monitor_risk`.

Interventions are applied to the action the robot's controller receives (robosuite
`robot.control`), after the environment has turned the policy's action into the 7-dimensional OSC
command: 6 arm dimensions, then the gripper. The policy-facing action can be any type (GR00T's
LIBERO env takes a dict); it is passed through untouched. Only the arm dimensions are changed:
  none     monitor and randomization only, actions unchanged
  scale    a[:6] *= param                       (slow down; param in (0, 1])
  smooth   y = param * y_prev + (1 - param) * a[:6]   (low-pass; param in [0, 1))
"""
import json
import os

import numpy as np

from degradation_injection import ContactState, TransmissionEnvWrapper

GENERIC = ["mean_action_magnitude", "action_total_variation", "joint_vel_rms", "ee_path_length"]
STATE = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]
INTERVENTIONS = ("none", "scale", "smooth")
LOG_FIELDS = ["monitor_decided", "monitor_risk", "monitor_flag", "treated", "intervention",
              "intervention_param", "decision_step", "monitor_task", "monitor_model"]


def prefix_features(buf):
    """The monitor's eight features from a per-step diagnostics buffer.

    Same arithmetic as TransmissionEnvWrapper's episode summary, with the transmission
    statistics counted on physics steps (the `*_phys` columns), which is how
    analysis/v02_prepare.py feeds them to the frozen models."""
    n = len(buf)
    transmitted = np.concatenate([d["transmitted_torque"] for d in buf])
    reldisp = np.concatenate([d["relative_displacement"] for d in buf])
    actions = np.stack([d["action"] for d in buf])
    joint_vels = np.stack([d["joint_vel"] for d in buf])
    f = {
        "mean_action_magnitude": float(np.mean(np.linalg.norm(actions, axis=-1))),
        "action_total_variation": (float(np.mean(np.linalg.norm(np.diff(actions, axis=0), axis=-1)))
                                   if n > 1 else 0.0),
        "joint_vel_rms": float(np.sqrt(np.mean(joint_vels ** 2))),
        "mean_abs_relative_displacement": float(np.mean(np.abs(reldisp))),
        "reversal_rate": int(sum(d["phys_reversals"] for d in buf)) / max(n, 1),
        "contact_ratio": float(np.mean([d["phys_contact_frac"] for d in buf])),
        "mean_abs_transmitted_torque": float(np.mean(np.abs(transmitted))),
    }
    ee = [d["ee_pos"] for d in buf if d.get("ee_pos") is not None]
    if len(ee) > 1:
        f["ee_path_length"] = float(np.mean(np.linalg.norm(np.diff(np.stack(ee), axis=0), axis=-1)))
    else:
        f["ee_path_length"] = 0.0
    return f


class MonitorModel:
    """Logistic model on standardized features. P(success) = sigmoid(const + sum coef * z)."""

    def __init__(self, features, mean, std, coef, const, threshold=None, task=None, name=None):
        self.features = list(features)
        self.mean = np.asarray(mean, float)
        self.std = np.asarray(std, float)
        self.coef = np.asarray(coef, float)
        self.const = float(const)
        self.threshold = threshold
        self.task = task
        self.name = name

    @classmethod
    def from_json(cls, path, model="M_GS"):
        with open(path) as f:
            spec = json.load(f)
        m = spec["models"][model]
        online = spec.get("online", {})
        threshold = online.get("risk_threshold_by_model", {}).get(model)
        if threshold is None and online.get("model") == model:
            threshold = online.get("risk_threshold")
        return cls(m["features"], m["mean"], m["std"], m["coef"], m["const"],
                   threshold=threshold, task=spec.get("task"), name=model)

    def failure_risk(self, X):
        """X: dict of base feature names, or an (n, k) array in self.features order."""
        if isinstance(X, dict):
            X = np.array([[X[_base(f)] for f in self.features]])
        z = (np.asarray(X, float) - self.mean) / self.std
        return 1.0 - 1.0 / (1.0 + np.exp(-(self.const + z @ self.coef)))


def _base(name):
    """'prefix200_reversal_rate' -> 'reversal_rate'."""
    return name.split("_", 1)[1] if name.startswith("prefix") else name


class MonitoredTransmissionEnvWrapper(TransmissionEnvWrapper):
    def __init__(self, env, backlash_rad_fn, monitor: MonitorModel, intervention="none",
                 intervention_param=None, treat_prob=0.5, treat_seed=0, decision_step=200, **kwargs):
        if intervention not in INTERVENTIONS:
            raise ValueError(f"intervention must be one of {INTERVENTIONS}, got {intervention!r}")
        if intervention == "scale" and not (0 < intervention_param <= 1):
            raise ValueError("scale needs 0 < param <= 1")
        if intervention == "smooth" and not (0 <= intervention_param < 1):
            raise ValueError("smooth needs 0 <= param < 1")
        if monitor.threshold is None:
            raise ValueError("monitor has no frozen risk threshold")
        extra = dict(kwargs.pop("extra_log_fields", None) or {})
        extra.update({k: "" for k in LOG_FIELDS})
        super().__init__(env, backlash_rad_fn, extra_log_fields=extra, **kwargs)
        self.monitor = monitor
        self.intervention = intervention
        self.intervention_param = intervention_param
        self.treat_prob = float(treat_prob)
        self.treat_seed = int(treat_seed)
        self.decision_step = int(decision_step)
        self._first_seed = None
        self._n_episodes = 0
        self._new_episode_state()

    def _new_episode_state(self):
        self._decided = False
        self._risk = None
        self._flag = None
        self._treated = None
        self._active = False
        self._last_raw = None
        self._smooth_prev = None
        self._current_out = None

    def reset(self, **kwargs):
        if self._episode_diag_buffer:          # the base class flushes the finished episode now
            self.extra_log_fields.update({
                "monitor_decided": self._decided,
                "monitor_risk": "" if self._risk is None else self._risk,
                "monitor_flag": "" if self._flag is None else self._flag,
                "treated": "" if self._treated is None else self._treated,
                "intervention": self.intervention,
                "intervention_param": "" if self.intervention_param is None else self.intervention_param,
                "decision_step": self.decision_step,
                "monitor_task": self.monitor.task or "",
                "monitor_model": self.monitor.name or "",
            })
            self._n_episodes += 1
        if self._first_seed is None and kwargs.get("seed") is not None:
            self._first_seed = int(kwargs["seed"])
        result = super().reset(**kwargs)
        self._new_episode_state()
        return result

    def _attach_to_current_robot(self):
        """Attach the transmission model (base class), then hook the controller input.

        robosuite calls robot.control() once per physics step with the same action, and with
        policy_step=True on the first of them. The intervention is computed once per env.step()
        (on that first call) and reused for the other physics steps, so the smoothing filter
        advances once per control step."""
        super()._attach_to_current_robot()
        robot = self.env.unwrapped._env.robots[0]
        inner = robot.control

        def control_with_intervention(action, policy_step=False):
            if policy_step:
                raw = np.array(action, dtype=np.float64, copy=True)
                if raw.ndim != 1 or raw.shape[0] < 7:
                    raise ValueError(f"expected a 7-dim OSC controller action, got shape {raw.shape}")
                self._current_out = None
                if self._active:
                    out = raw.copy()
                    if self.intervention == "scale":
                        out[:6] *= self.intervention_param
                    elif self.intervention == "smooth":
                        p = self.intervention_param
                        self._smooth_prev = p * self._smooth_prev + (1 - p) * raw[:6]
                        out[:6] = self._smooth_prev
                    self._current_out = out
                self._last_raw = raw[:6].copy()
            if self._current_out is not None:
                action = self._current_out
            return inner(action, policy_step=policy_step)

        robot.control = control_with_intervention

    def step(self, action):
        result = super().step(action)
        if not self._decided and len(self._episode_diag_buffer) >= self.decision_step:
            self._decide()
        return result

    def _decide(self):
        feats = prefix_features(self._episode_diag_buffer[: self.decision_step])
        self._risk = float(self.monitor.failure_risk(feats)[0])
        self._flag = bool(self._risk >= self.monitor.threshold)
        rng = np.random.default_rng([self.treat_seed, self._first_seed or 0, self._n_episodes])
        self._treated = bool(rng.random() < self.treat_prob)   # drawn without looking at the flag
        self._decided = True
        self._active = self._treated and self.intervention != "none"
        if self._active and self.intervention == "smooth":
            self._smooth_prev = self._last_raw.copy()


def transmission_wrapper_from_env(env, backlash_rad_fn, **kwargs):
    """Drop-in for TransmissionEnvWrapper(env, backlash_rad_fn, **kwargs).

    With neither LIBERO_MONITOR_JSON nor LIBERO_COMPENSATION set it returns exactly
    TransmissionEnvWrapper(env, backlash_rad_fn, **kwargs). With LIBERO_MONITOR_JSON, a
    MonitoredTransmissionEnvWrapper configured from LIBERO_MONITOR_MODEL, LIBERO_INTERVENTION,
    LIBERO_INTERVENTION_PARAM, LIBERO_TREAT_PROB, LIBERO_TREAT_SEED and LIBERO_DECISION_STEP. With
    LIBERO_COMPENSATION (none or gap_pd; v0.3c), a CompensatedTransmissionEnvWrapper, gains from
    LIBERO_COMP_STIFFNESS, LIBERO_COMP_DAMPING, LIBERO_COMP_MAX_TORQUE, LIBERO_COMP_DEADBAND
    and LIBERO_COMP_BACKLASH_SCALE
    (defaults in sim/compensation.py). `none` runs the v0.2 physics through the same code path. sim/scripts/setup_v03b.sh uses it to make a copy of an already patched
    rollout_policy.py by changing one import line:
        from monitor_intervention import transmission_wrapper_from_env as TransmissionEnvWrapper
    """
    monitor_json = os.environ.get("LIBERO_MONITOR_JSON")
    comp_mode = os.environ.get("LIBERO_COMPENSATION")
    if comp_mode:
        if monitor_json:
            raise ValueError("LIBERO_COMPENSATION and LIBERO_MONITOR_JSON cannot be combined")
        from compensation import CompensatedTransmissionEnvWrapper, CompensationConfig
        default = CompensationConfig(mode=comp_mode)

        def num(name, value):
            v = os.environ.get(name)
            return value if v in (None, "") else float(v)

        cfg = CompensationConfig(mode=comp_mode,
                                 stiffness=num("LIBERO_COMP_STIFFNESS", default.stiffness),
                                 damping=num("LIBERO_COMP_DAMPING", default.damping),
                                 max_torque=num("LIBERO_COMP_MAX_TORQUE", default.max_torque),
                                 torque_deadband=num("LIBERO_COMP_DEADBAND", default.torque_deadband),
                                 backlash_scale=num("LIBERO_COMP_BACKLASH_SCALE", default.backlash_scale))
        return CompensatedTransmissionEnvWrapper(env, backlash_rad_fn, compensation=cfg, **kwargs)
    if not monitor_json:
        return TransmissionEnvWrapper(env, backlash_rad_fn, **kwargs)
    param = os.environ.get("LIBERO_INTERVENTION_PARAM")
    return MonitoredTransmissionEnvWrapper(
        env, backlash_rad_fn,
        monitor=MonitorModel.from_json(monitor_json, model=os.environ.get("LIBERO_MONITOR_MODEL", "M_G")),
        intervention=os.environ.get("LIBERO_INTERVENTION", "none"),
        intervention_param=None if param in (None, "") else float(param),
        treat_prob=float(os.environ.get("LIBERO_TREAT_PROB", "0.5")),
        treat_seed=int(os.environ.get("LIBERO_TREAT_SEED", "0")),
        decision_step=int(os.environ.get("LIBERO_DECISION_STEP", "200")),
        **kwargs,
    )


def wrap_from_env(env):
    """Wrap a LIBERO env according to environment variables (see rollout_policy_patch_v03.py).

    Without LIBERO_MONITOR_JSON this builds exactly the TransmissionEnvWrapper that the v0.2
    patch block built."""
    if os.environ.get("LIBERO_JOINT_TRANSMISSION", "0") != "1":
        return env
    backlash_rad = float(os.environ.get("LIBERO_BACKLASH_RAD", "0.0"))
    extra = {}
    nas = os.environ.get("LIBERO_EXTRA_LOG_N_ACTION_STEPS")
    if nas is not None:
        extra["n_action_steps"] = int(nas)
    return transmission_wrapper_from_env(
        env,
        lambda: backlash_rad,
        diagnostic_log_path=os.environ.get("LIBERO_DIAGNOSTIC_LOG"),
        extra_log_fields=extra,
        trajectory_save_dir=os.environ.get("LIBERO_TRAJECTORY_SAVE_DIR"),
        trajectory_save_prefix=os.environ.get("LIBERO_TRAJECTORY_SAVE_PREFIX", "episode"),
    )


__all__ = ["prefix_features", "MonitorModel", "MonitoredTransmissionEnvWrapper", "wrap_from_env",
           "transmission_wrapper_from_env",
           "GENERIC", "STATE", "ContactState"]
