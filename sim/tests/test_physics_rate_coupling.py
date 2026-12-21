"""Tests that would have caught the v0.1.1 timestep bug (see docs/erratum-2026-12.md).

The old tests called JointTorqueTransmissionAdapter.step() directly with dt = 0.002 s, so
they never exercised the way robosuite actually calls the adapter: robot.control() runs on
every physics step, i.e. 25 times per env.step(). These tests drive the adapter through
attach_transmission_adapter() / TransmissionEnvWrapper inside a minimal stand-in for
robosuite 1.4's MujocoEnv.step() loop, so no robosuite install is needed.
"""
import csv

import numpy as np

from degradation_injection import (
    ContactState,
    JointTorqueTransmissionAdapter,
    TransmissionEnvWrapper,
    attach_transmission_adapter,
)

PHYSICS_DT = 0.002
CONTROL_DT = 0.05
N_J = 2


class _Opt:
    timestep = PHYSICS_DT


class _Model:
    opt = _Opt()


class _Data:
    def __init__(self):
        self.ctrl = np.zeros(N_J)


class _Sim:
    def __init__(self):
        self.model = _Model()
        self.data = _Data()


class _Controller:
    ee_pos = np.zeros(3)


class FakeRobot:
    """The attributes attach_transmission_adapter() touches on a robosuite SingleArm."""

    control_freq = 1.0 / CONTROL_DT

    def __init__(self, torque_fn):
        self.sim = _Sim()
        self.q = np.zeros(N_J)
        self.qd = np.zeros(N_J)
        self.torques = np.zeros(N_J)
        self._ref_joint_actuator_indexes = list(range(N_J))
        self._ref_joint_pos_indexes = list(range(N_J))
        self.controller = _Controller()
        self.torque_fn = torque_fn
        self.k = 0                         # physics-step counter

    @property
    def _joint_positions(self):
        return self.q.copy()

    @property
    def _joint_velocities(self):
        return self.qd.copy()

    def control(self, action, policy_step=False):
        self.torques = self.torque_fn(self.k, np.asarray(action, dtype=float))
        self.sim.data.ctrl[:] = self.torques
        self.k += 1


class FakeMujocoEnv:
    """Mirrors robosuite 1.4 MujocoEnv.step(): control() once per physics step."""

    def __init__(self, torque_fn, link_inertia=0.5, link_damping=2.0):
        self.torque_fn = torque_fn
        self.link_inertia, self.link_damping = link_inertia, link_damping
        self.robots = [FakeRobot(torque_fn)]

    def reset(self, **kwargs):
        self.robots = [FakeRobot(self.torque_fn)]    # robosuite builds a new Robot per reset
        return np.zeros(4), {}

    def step(self, action):
        r = self.robots[0]
        policy_step = True
        for _ in range(int(round(CONTROL_DT / PHYSICS_DT))):
            r.control(action, policy_step=policy_step)
            tau = r.sim.data.ctrl
            r.qd = r.qd + (tau - self.link_damping * r.qd) / self.link_inertia * PHYSICS_DT
            r.q = r.q + r.qd * PHYSICS_DT
            policy_step = False
        return np.zeros(4), 0.0, False, False, {"success": False}


class _Unwrapped:
    def __init__(self, env):
        self._env = env


class GymLike:
    """What TransmissionEnvWrapper sees from LIBERO: env.unwrapped._env.robots[0]."""

    def __init__(self, env):
        self._inner = env
        self.unwrapped = _Unwrapped(env)
        self.action_space = self.observation_space = None

    def reset(self, **kwargs):
        return self._inner.reset(**kwargs)

    def step(self, action):
        return self._inner.step(action)


def _constant_torque(k, action):
    return np.full(N_J, 5.0)


def test_adapter_integrates_one_control_period_per_env_step():
    env = FakeMujocoEnv(_constant_torque)
    robot = env.robots[0]
    adapter = JointTorqueTransmissionAdapter(n_joints=N_J)
    seen = []
    orig = adapter.step

    def spy(*a, **k):
        seen.append(k["dt"])
        return orig(*a, **k)

    adapter.step = spy
    attach_transmission_adapter(robot, adapter, backlash_rad_fn=lambda: 0.05)
    for _ in range(3):
        env.step(np.zeros(N_J))
        diag = robot._last_transmission_diagnostics
        assert diag["phys_n_calls"] == 25
        assert abs(diag["phys_t_integrated"] - CONTROL_DT) < 1e-12, (
            f"adapter integrated {diag['phys_t_integrated']} s in one env.step(); must be {CONTROL_DT} s")
    assert len(seen) == 75
    assert abs(sum(seen) - 3 * CONTROL_DT) < 1e-12


def test_wrapper_logs_adapter_time_per_step_and_seed(tmp_path):
    log = tmp_path / "diag.csv"
    w = TransmissionEnvWrapper(GymLike(FakeMujocoEnv(_constant_torque)), backlash_rad_fn=lambda: 0.05,
                               diagnostic_log_path=str(log))
    for seed in (11, 12):
        w.reset(seed=seed)
        for _ in range(20):
            w.step(np.zeros(N_J))
    w.reset()                                            # flushes episode 2
    rows = list(csv.DictReader(open(log)))
    assert [r["reset_seed"] for r in rows] == ["11", "12"]
    for r in rows:
        assert abs(float(r["adapter_time_per_step"]) - CONTROL_DT) < 1e-9
        assert float(r["adapter_calls_per_step"]) == 25.0


def test_reversals_between_policy_steps_are_counted():
    # Torque flips sign every 5 physics steps: 5 times inside each env.step().
    def flip(k, action):
        return np.full(N_J, 40.0 if (k // 5) % 2 == 0 else -40.0)

    env = FakeMujocoEnv(flip, link_inertia=0.05, link_damping=0.5)
    robot = env.robots[0]
    adapter = JointTorqueTransmissionAdapter(n_joints=N_J)
    attach_transmission_adapter(robot, adapter, backlash_rad_fn=lambda: 1e-3)
    phys, last_states = 0, []
    for _ in range(10):
        env.step(np.zeros(N_J))
        d = robot._last_transmission_diagnostics
        phys += d["phys_reversals"]
        last_states.append(d["contact_state"].copy())
    # what v0.1.1 counted: flips between the end-of-step snapshots only
    seq = np.stack(last_states)
    policy_level = 0
    for j in range(N_J):
        nz = seq[:, j][seq[:, j] != ContactState.FREE]
        policy_level += int(np.sum(nz[1:] != nz[:-1]))
    assert phys >= 4 * 10, f"expected several flank changes per env.step, counted {phys}"
    assert phys > policy_level


def test_zero_backlash_still_bypasses_and_reports_time():
    env = FakeMujocoEnv(_constant_torque)
    robot = env.robots[0]
    attach_transmission_adapter(robot, JointTorqueTransmissionAdapter(n_joints=N_J), backlash_rad_fn=lambda: 0.0)
    env.step(np.zeros(N_J))
    d = robot._last_transmission_diagnostics
    assert np.allclose(d["transmitted_torque"], 5.0)      # exact pass-through at b = 0
    assert abs(d["phys_t_integrated"] - CONTROL_DT) < 1e-12
    assert d["phys_reversals"] == 0
