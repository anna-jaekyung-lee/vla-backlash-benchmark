"""pi0.5 client (sim/pi05_integration/rollout_pi05.py): action format, chunking, settle steps, seeds."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pi05_integration"))
import rollout_pi05 as rp  # noqa: E402


def _libero_env_gripper(g):
    """LiberoEnv.step: normalize_gripper_action (binarized), then invert_gripper_action."""
    return -np.sign(2 * g - 1)


@pytest.mark.parametrize("a", [-1.0, -0.3, 0.2, 1.0, 1.07])
def test_gripper_reaches_the_robot_with_the_sign_the_policy_chose(a):
    out = rp.to_env_action([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, a])
    assert _libero_env_gripper(out["action.gripper"][0]) == np.sign(a)
    np.testing.assert_allclose([out[k][0] for k in rp.ACTION_KEYS[:6]], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


class Env:
    def __init__(self, succeed_at=None):
        self.succeed_at, self.actions, self.seeds = succeed_at, [], []

    def reset(self, seed=None):
        self.seeds.append(seed)
        self.t = 0
        return {"t": 0}, {"success": False}

    def step(self, action):
        self.t += 1
        self.actions.append(action)
        return {"t": self.t}, 0.0, False, False, {"success": self.t == self.succeed_at}


def test_settle_then_replan_every_five_steps():
    calls = []

    def infer(o):
        calls.append(o["t"])
        return {"actions": np.full((10, 7), o["t"] / 100)}

    env = Env()
    assert rp.run_episode(env, infer, lambda o: o, 3, 27, 5) == (False, 27)
    assert calls == [10, 15, 20, 25] and env.seeds == [3]
    x = [a["action.x"][0] for a in env.actions]
    np.testing.assert_allclose(x, [0] * 10 + [.10] * 5 + [.15] * 5 + [.20] * 5 + [.25] * 2)
    assert all(_libero_env_gripper(a["action.gripper"][0]) == -1 for a in env.actions[:10])   # open while idle


def test_success_ends_the_episode_and_short_chunks_are_an_error():
    env = Env(succeed_at=13)
    assert rp.run_episode(env, lambda o: {"actions": np.zeros((10, 7))}, lambda o: o, None, 100, 5) == (True, 13)
    with pytest.raises(ValueError):
        rp.run_episode(Env(), lambda o: {"actions": np.zeros((3, 7))}, lambda o: o, None, 100, 5)


def test_episode_split():
    assert rp.split(100, 5) == [20] * 5 and rp.split(7, 5) == [2, 2, 1, 1, 1] and rp.split(2, 5) == [1, 1, 0, 0, 0]


def test_v05_client_differs_only_in_the_factory():
    import inspect
    import rollout_pi05_v05 as v5
    src_old = inspect.getsource(rp.worker).replace("from monitor_intervention import wrap_from_env", "")
    src_new = inspect.getsource(v5.worker).replace("from compensation_sensing import wrap_from_env", "")
    for name in ("make_env", "run_episode", "to_policy_obs"):
        src_new = src_new.replace(f"base.{name}", name)

    def tokens(src):
        return [ln.split("#")[0].split() for ln in src.splitlines() if ln.split("#")[0].strip()]
    assert tokens(src_old) == tokens(src_new)


def test_v06_client_differs_only_in_the_factory():
    import inspect
    import rollout_pi05_v05 as v5
    import rollout_pi05_v06 as v6
    assert inspect.getsource(v5.worker).replace("compensation_sensing", "compensation_motor") == inspect.getsource(v6.worker)
    assert inspect.getsource(v5.main) == inspect.getsource(v6.main)
