"""LIBERO rollouts of pi0.5 (openpi) through the same environment and transmission model as GR00T.

The policy runs in openpi's own server (scripts/serve_policy.py). This client uses Isaac-GR00T's
LiberoEnv, so the simulator, the reset procedure, the success check and the backlash model are the
ones used for the GR00T results; only the policy differs. The backlash model and the compensator
are configured with the same LIBERO_* environment variables (sim/monitor_intervention.py).

Follows openpi's examples/libero/main.py for the policy side: 224 x 224 padded images, 8-dim
state, 5 executed actions per 10-step chunk, and 10 idle steps after each reset while objects
settle. The idle steps go through the transmission model and count as control steps in the logs.
Unlike that script, resets are randomized by seed (as for GR00T), not taken from the benchmark's
fixed initial states, and an error stops the run instead of being counted as a failure.

Each of --n_envs worker processes runs its own environment, with seed + worker index on its first
reset, and a fixed share of the episodes, so short episodes are not over-represented.

Run from the Isaac-GR00T checkout in its LIBERO environment; see setup_pi05.sh.
"""
import argparse
import collections
import multiprocessing as mp
import os
import sys

import numpy as np

SETTLE_STEPS = 10
IMAGE_SIZE = 224
ACTION_KEYS = ["action.x", "action.y", "action.z", "action.roll", "action.pitch", "action.yaw", "action.gripper"]


def to_policy_obs(obs, image_tools):
    def image(key):
        img = np.ascontiguousarray(obs[key])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, IMAGE_SIZE, IMAGE_SIZE))

    state = np.concatenate([np.ravel(obs[f"state.{k}"]) for k in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")])
    if state.shape != (8,):
        raise ValueError(f"expected an 8-dim state, got {state.shape}")
    return {"observation/image": image("video.image"), "observation/wrist_image": image("video.wrist_image"),
            "observation/state": state, "prompt": str(obs["annotation.human.action.task_description"])}


def to_env_action(action):
    """pi0.5's LIBERO action (gripper -1 open, +1 closed) -> LiberoEnv's dict (gripper 1 open, 0 closed).

    LiberoEnv maps its gripper value g to -sign(2 g - 1); g = (1 - a) / 2 makes that sign(a)."""
    a = np.array(action, dtype=np.float64)
    if a.shape != (7,):
        raise ValueError(f"expected a 7-dim action, got {a.shape}")
    a[6] = (1.0 - a[6]) / 2.0
    return {k: np.array([v]) for k, v in zip(ACTION_KEYS, a)}


def run_episode(env, infer, make_obs, seed, max_steps, replan_steps):
    """Returns (success, control steps). max_steps includes the settle steps."""
    obs, info = env.reset(seed=seed) if seed is not None else env.reset()
    idle = to_env_action([0.0] * 6 + [-1.0])
    plan = collections.deque()
    for t in range(max_steps):
        if t < SETTLE_STEPS:
            action = idle
        else:
            if not plan:
                chunk = np.asarray(infer(make_obs(obs))["actions"])
                if len(chunk) < replan_steps:
                    raise ValueError(f"policy returned {len(chunk)} actions, need {replan_steps}")
                plan.extend(chunk[:replan_steps])
            action = to_env_action(plan.popleft())
        obs, _, done, truncated, info = env.step(action)
        if info["success"] or done or truncated:
            return bool(info["success"]), t + 1
    return False, max_steps


def make_env(task_name):
    from gr00t.eval.sim.LIBERO.libero_env import LiberoEnv
    from libero.libero import benchmark, get_libero_path
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    tasks = [suite.get_task(i) for i in range(suite.get_num_tasks())]
    task = next((t for t in tasks if t.name == task_name), None)
    if task is None:
        raise ValueError(f"{task_name!r} is not a LIBERO-10 task; choose from {[t.name for t in tasks]}")
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    return LiberoEnv(task_bddl_file=bddl, task_description=task.language)


def worker(index, n_episodes, a):
    from monitor_intervention import wrap_from_env
    from openpi_client import image_tools, websocket_client_policy
    np.random.seed(a.seed + index)
    env = wrap_from_env(make_env(a.task))
    if hasattr(env, "extra_log_fields"):
        env.extra_log_fields["policy"] = a.policy_name
    client = websocket_client_policy.WebsocketClientPolicy(a.host, a.port)
    for ep in range(n_episodes):
        ok, steps = run_episode(env, client.infer, lambda o: to_policy_obs(o, image_tools),
                                a.seed + index if ep == 0 else None, a.max_steps, a.replan_steps)
        print(f"worker {index} episode {ep + 1}/{n_episodes} steps {steps}", flush=True)
    env.reset()          # the wrapper writes an episode's row at the following reset


def warm_up(host, port):
    """One request before the workers connect. The server compiles on its first inference and is
    unresponsive meanwhile (a minute or so), which would time out other connections."""
    from openpi_client import websocket_client_policy
    blank = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    out = websocket_client_policy.WebsocketClientPolicy(host, port).infer(
        {"observation/image": blank, "observation/wrist_image": blank, "observation/state": np.zeros(8),
         "prompt": "warm up"})
    print("policy ready, action chunk", np.asarray(out["actions"]).shape, flush=True)


def split(n, k):
    return [n // k + (i < n % k) for i in range(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--n_episodes", type=int, default=100)
    ap.add_argument("--n_envs", type=int, default=5)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max_steps", type=int, default=720)
    ap.add_argument("--replan_steps", type=int, default=5)
    ap.add_argument("--policy_name", default="pi05_libero")
    a = ap.parse_args()
    warm_up(a.host, a.port)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(i, n, a)) for i, n in enumerate(split(a.n_episodes, a.n_envs)) if n]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    bad = [i for i, p in enumerate(procs) if p.exitcode != 0]
    if bad:
        sys.exit(f"workers failed: {bad}")


if __name__ == "__main__":
    main()
