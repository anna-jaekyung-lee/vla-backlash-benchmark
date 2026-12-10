# Reproducing the simulation results

You need a Linux machine with an NVIDIA GPU that can serve the GR00T N1.7
checkpoint, and
[NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) with its LIBERO
evaluation environment. Steps 1–2 follow that repository's own LIBERO
instructions; only step 3 is specific to this project.

## 1. Install Isaac-GR00T and the LIBERO environment

Follow Isaac-GR00T's README for the main environment and for
`gr00t/eval/sim/LIBERO` (it builds a separate `uv` venv for LIBERO/robosuite).
Download the GR00T N1.7 LIBERO checkpoints:

- `GR00T-N1.7-LIBERO/libero_10`: primary policy
- `GR00T-N1.7-LIBERO/libero_spatial`: cross-checkpoint transfer

Video recording needs `ffmpeg` on `PATH` in the client shell; without it the
rollout workers crash with `RuntimeError: ffmpeg is required`. Either install
it or leave the video directory unset.

## 2. Start a policy server

```bash
cd Isaac-GR00T
uv run python gr00t/eval/run_gr00t_server.py \
    --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
    --embodiment-tag LIBERO_PANDA \
    --use-sim-policy-wrapper \
    --port 5678
```

Wait for `Server is ready and listening`. If the client runs on another node,
use that node's IP address as `POLICY_HOST`; hostnames did not always resolve
between compute nodes in our setup.

## 3. Patch the rollout script

Paste [`sim/gr00t_integration/rollout_policy_patch.py`](../sim/gr00t_integration/rollout_policy_patch.py)
into `gr00t/eval/rollout_policy.py`, inside `get_libero_env_fn()`, right after
the LIBERO env is created. It does nothing unless `LIBERO_JOINT_TRANSMISSION=1`.

Sanity check before a long sweep: with `LIBERO_BACKLASH_RAD=0` success should
match the unpatched baseline (0.85–0.91 on our tasks), and at `0.1` it should
drop clearly. If success stays at baseline for every severity, the adapter is
not attached (this exact bug cost us one full sweep; see the development log).

## 4. Collect data

From the Isaac-GR00T root, LIBERO venv active:

```bash
export POLICY_HOST=<server ip> POLICY_PORT=5678

# exploratory grid, 50 episodes per severity
BACKLASH_GRID="0 0.01 0.02 0.05 0.1 0.2 0.5 1.0" \
  bash /path/to/vla-backlash-benchmark/sim/scripts/run_sweep.sh \
  KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it scene3_sweep.csv 50 5

# confirmatory grid (default), 40 requested per severity
bash /path/to/vla-backlash-benchmark/sim/scripts/run_sweep.sh <task> scene3_replicate.csv 40 5

# replanning-cadence intervention (Sec. 6)
bash /path/to/vla-backlash-benchmark/sim/scripts/run_causal_mediation.sh <task> scene3_actionsteps.csv 30
```

Tasks (LIBERO-10):

| Paper name | `libero_sim/` task string |
|---|---|
| SCENE3 | `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it` |
| SCENE4 | `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it` |
| LIVING_ROOM2 | `LIVING_ROOM_SCENE2_<task>`: one of the two LIVING_ROOM_SCENE2 tasks in LIBERO-10 (exact string to be added) |

With `n_envs=5`, requesting 40 episodes gives about 44 per severity: each
vectorized env runs whole episodes, so the count rounds up. The integrity
audit script accounts for this.

Per-step torque traces (used as sealed replay profiles for the hardware H2
experiment) are saved when `LIBERO_TRAJECTORY_SAVE_DIR` is set.

## 5. Keep fit, validation and test separate

The paper's numbers depend on this discipline more than on any single script:

1. **Replicate 1**: fit every model here.
2. **Replicate 2**: check held-out performance. Anything you change after
   looking at it makes it a validation set, not a test set.
3. **Freeze** feature definitions, model specs and analysis code (commit them).
4. **Replicate 3**: collect fresh data, run `replicate3_integrity_audit.py`,
   then run the frozen analysis **once**.

Before analysis, check that the copy of `degradation_injection.py` your
rollouts import is the one in this repo: a new CSV should contain an
`ee_path_length_cumulative` column, and `ee_path_length` should be around
0.005 (metres per step), not around 1.5. An outdated copy on the cluster is
how most of the paper's data ended up with the cumulative value.

## 6. Analyze

Put new CSVs in `data/raw/` under the names the scripts expect, or edit the
paths in `analysis/reproduce_all.sh`, then run it. See
[`analysis/README.md`](../analysis/README.md).
