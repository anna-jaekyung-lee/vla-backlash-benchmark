# Pre-registration: v0.3a early-failure monitor

28 December 2026. Committed before any R4 data exist. The plan for all of v0.3 is in
[`plan-v0.3.md`](plan-v0.3.md).

## Where this comes from

v0.2 found that the first 200 control steps of an episode predict its failure beyond the
imposed backlash, mostly through generic motion statistics
([README](../README.md#results-v02)). After v0.2 was released, an exploratory analysis
(models fit on R1, evaluated on R2 and R3) asked how useful that is as a monitor: flag the
riskiest 20% of episodes at step 200, and count the share of failures caught. Without using the
backlash value, the monitor caught 0.73–0.77 of failures in SCENE4 and LIVING_ROOM2, against
0.50–0.54 when flagging by the imposed backlash. In SCENE3 the two were equal (about 0.34). R2
and R3 agreed. This pre-registration tests that result on a new replicate, R4.

## Hypothesis

At step 200, a monitor that sees only the first 200 steps' motion and transmission statistics,
and not the backlash, catches a larger share of failures than flagging by the imposed backlash,
at the same flag rate of 20%.

Based on the exploratory analysis, we expect this to hold in SCENE4 and LIVING_ROOM2 and not
in SCENE3.

## Monitor (frozen in this commit)

`models/v03_monitor_<task>.json`, written by `analysis/v03_fit_monitor.py`. One logistic
regression per task, fit on all 2,130–2,143 v0.2 episodes of that task that were still running
at step 200 (R1–R3, b = 0 excluded). The files record the SHA-256 of every data file used.

| Model | Inputs |
|---|---|
| M_GS (the monitor) | first 200 steps: mean action magnitude, action total variation, joint-velocity RMS, end-effector path per step; mean relative displacement, reversal rate, contact ratio, mean transmitted torque (reversals and contact counted on physics steps) |
| M_B (comparator) | imposed backlash level only |
| M_all (secondary) | both |

Features are standardized with the fitting data's mean and SD, as in
`held_out_model_ladder.py`.

## Data: R4

- Base seed 202612234. Same three tasks, same 8 levels (0, 1e-4, 0.05, 0.1, 0.15, 0.2, 0.3,
  0.5 rad), 100 episodes requested per level, `n_envs` = 5, same checkpoint.
- Same simulation code as v0.2: `degradation_injection.py` and the cluster `rollout_policy.py`
  with the hashes in [`data/v02/code_sha256.txt`](../data/v02/code_sha256.txt). The v0.3b code
  (`sim/monitor_intervention.py`, the v0.3 patch block) is not used for R4.
- Each job records this commit's hash. The analysis refuses files without it, with other code
  hashes, or with another seed.
- Reruns follow the v0.2 rules: a job that fails its integrity checks, or crashes before
  writing data, is rerun with the same seed, and the rerun is logged.

## Analysis population

Episodes with b > 0 that were still running at step 200 (`n_steps` > 200). b = 0 is
collected for continuity and excluded, as in v0.2.

## Primary test

For each task:

1. Score every episode with M_GS and with M_B.
2. Under each model, flag the 20% of episodes with the highest failure risk. Under M_B,
   episodes at the cut-off level are tied, so they are flagged in equal part (the expected value
   under random tie-breaking).
3. Recall = flagged failures / all failures. The statistic is recall(M_GS) − recall(M_B).
4. 95% CI from a paired episode-level bootstrap: 1000 resamples, seed 0, re-ranking within each
   resample.

**Decision rule:** supported for a task if the CI's lower bound is above 0. The hypothesis is
supported if that holds in at least 2 of the 3 tasks.

## Secondary results (reported, no decision rule)

- The same difference at flag rates of 10% and 30%.
- Recall of M_all at 20%.
- AUROC of M_GS, M_B and M_all on R4.
- Within-level AUROC of M_GS: how well it ranks failures inside one backlash level, where
  M_B cannot.
- The frozen online threshold (80th percentile of M_GS risk on R1–R3): the share of R4 it flags,
  and the recall at that threshold.
- Success among unflagged episodes under M_GS and M_B.

## Analysis code (frozen in this commit)

R4 is analyzed once, with:

```
python analysis/v03a_confirmatory.py <root>
```

| File | SHA-256 |
|---|---|
| `analysis/v03a_confirmatory.py` | `96029da2cb362de7709d7ecc1f793965533f82ae84f7f43bb40a72dc60a82cba` |
| `analysis/v03_monitor_lib.py` | `913839ed877bc1bef45f436cc2a84541879bb0940418f68f6afbd02dfcbe7d03` |
| `analysis/v02_prepare.py` | `b7131645172c73122332f069ef8df10c1ef59e7ce25e7b08166ecf8bad1271e7` |
| `sim/monitor_intervention.py` (feature names) | `603b1d0701620c9f9637f2ea0d5d9cbeaaf4ab4290a90a32f6b9b8cb4b864965` |
| `models/v03_monitor_scene3.json` | `fc0a61d182d247a5c73deb120262b6ad964329d0143806fedd5f740a190decb7` |
| `models/v03_monitor_scene4.json` | `2a8e9c4b14b791a9bcc9bb22dd2ca5b33302c94bf2f38c329f280a2b52110e88` |
| `models/v03_monitor_livingroom2.json` | `b3e664503b453723e18ac502106da74d48586a9334d9ecd45ccea384f33e2658` |

The analysis code was tested on a stand-in built from R3 (relabelled as R4). Because R3 is in
the fitting data, those numbers are in-sample and were used only to check that the script runs.

Deviations from this plan are logged in [`development-log.md`](development-log.md) with the date
and the reason.
