"""pi0.5 client for v0.5: rollout_pi05.py with the v0.5 wrapper factory.

Identical to rollout_pi05.py (whose hash is part of the v0.4 pre-registration and which is left
unchanged), except that each worker wraps its environment with compensation_sensing.wrap_from_env,
which adds LIBERO_COMP_SENSING to the v0.4 settings. Run like rollout_pi05.py.
"""
import argparse
import multiprocessing as mp
import sys

import numpy as np

import rollout_pi05 as base


def worker(index, n_episodes, a):
    from compensation_sensing import wrap_from_env
    from openpi_client import image_tools, websocket_client_policy
    np.random.seed(a.seed + index)
    env = wrap_from_env(base.make_env(a.task))
    if hasattr(env, "extra_log_fields"):
        env.extra_log_fields["policy"] = a.policy_name
    client = websocket_client_policy.WebsocketClientPolicy(a.host, a.port)
    for ep in range(n_episodes):
        ok, steps = base.run_episode(env, client.infer, lambda o: base.to_policy_obs(o, image_tools),
                                     a.seed + index if ep == 0 else None, a.max_steps, a.replan_steps)
        print(f"worker {index} episode {ep + 1}/{n_episodes} steps {steps}", flush=True)
    env.reset()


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
    base.warm_up(a.host, a.port)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(i, n, a)) for i, n in enumerate(base.split(a.n_episodes, a.n_envs)) if n]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    bad = [i for i, p in enumerate(procs) if p.exitcode != 0]
    if bad:
        sys.exit(f"workers failed: {bad}")


if __name__ == "__main__":
    main()
