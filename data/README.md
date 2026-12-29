# Data

> **Withdrawn v0.1.1 data: everything outside `v02/` (see [`../docs/erratum-2026-12.md`](../docs/erratum-2026-12.md)).**
> No row in these files is a valid measurement. Every episode also passed through a
> leftover action-space wear wrapper in the evaluation script, which added backlash that
> grew during the episode. In addition, rows with `backlash_rad > 0` came from a
> transmission model that integrated its motor 25× faster than real time. The files are
> kept unchanged as the record behind the erratum.

## `v06_pilot/`: v0.6 pilot, no link-side encoder (valid, exploratory)

`v06_pilot_<policy>_<task>_<arm>/b<value>.csv`, policy `gr00t` or `pi05`, arm `none`, `exact`,
`motor`, `motor_poor`; b = 0.1, 0.3, 0.5; base seeds 202612295 (GR00T) and 202612296 (pi0.5). The
motor-only arms log `comp_motor` and the calibration (`comp_b_hat*`, `comp_motor_*_hat`). Hashes:
`pilot_sha256.txt`. Summary: `python analysis/v06_pilot_summary.py data/v06_pilot`.

## `v05_R7R8/`: v0.5 replicates R7 (GR00T) and R8 (pi0.5) (valid, confirmatory)

Collected after the v0.5 pre-registration (commit `6965338`). `v05_<rep>_<task>_<arm>/b<value>.csv`,
rep `R7` (GR00T, base seed 202612293) or `R8` (pi0.5, base seed 202612294, openpi commit `215abfb`),
arm `none`, `exact`, `good`, `poor`; b = 1e-4, 0.1, 0.3, 0.5. About 200 episodes per file, 400 at
b = 1e-4; 24,187 in all. Hashes: `R7R8_sha256.txt`. Analysis:
`python analysis/v05_confirmatory.py data/v05_R7R8`.

## `v05_pilot/`: v0.5 sensing pilot (valid, exploratory)

`v05_pilot_<policy>_<task>_<arm>/b<value>.csv`, policy `gr00t` or `pi05`, arm `none`, `exact`,
`good`, `poor`; b = 1e-4, 0.3, 0.5; base seeds 202612291 (GR00T) and 202612292 (pi0.5). Sensing
columns `comp_sensing`, `comp_sense_*`. Hashes: `pilot_sha256.txt`. Summary:
`python analysis/v05_pilot_summary.py data/v05_pilot`.

## `v04_R6/`: pi0.5 replicate R6 (valid, confirmatory)

Collected after the v0.4 pre-registration (commit `6d15e1d`), base seed 202612286, openpi commit
`215abfb`. One directory per task and arm, as in `v03c_R5/`. About 200 episodes per file, 400 at
b = 1e-4; 10,800 in all. Hashes: `R6_sha256.txt`. Analysis:
`python analysis/v04_confirmatory.py data/v04_R6`.

## `v04_pi05_pilot/`: pi0.5 compensation pilot (valid, exploratory)

One directory per task and mode (`none`, `gap_pd`), b = 1e-4, 0.1, 0.2, 0.3, 0.5, 100 episodes each,
base seed 202612285. Hashes: `pilot_sha256.txt`. Summary:
`python analysis/v04_pilot_summary.py data/v04_pi05_pilot`.

## `v04_pi05_nominal/`: pi0.5 without backlash (valid)

`task<0-9>.csv`, one file per LIBERO-10 task (name in `_run.txt`), 50 episodes each, b = 0, base seed
202612284. Columns as in `v02/` plus `policy`. Hashes: `nominal_sha256.txt`.

## `v03c_R5/`: replicate R5 (valid, confirmatory)

Collected after the v0.3c pre-registration (commit `8b104a4`), base seed 202612283. One directory
per task and arm: `none`, `gap_pd` (told the true b), `gap_pd_lo` (0.7 b), `gap_pd_hi` (1.3 b).
About 204 episodes per file, 404 at b = 1e-4; 10,989 in all. `_code.sha256` and `_run.txt` as in
`v03a/`. Hashes: `R5_sha256.txt`. Analysis: `python analysis/v03c_confirmatory.py data/v03c_R5`.

## `v03c_pilot/`: v0.3c compensation pilot (valid, exploratory)

One directory per task and mode (`none`, `gap_pd`), b = 1e-4, 0.1, 0.2, 0.3, 0.5, base seed
202612282. Columns as in `v02/` plus `compensation`, `comp_*`. Hashes: `pilot_sha256.txt`.
Summary: `python analysis/v03c_pilot_summary.py data/v03c_pilot`.

## `v03b_pilot/`: v0.3b intervention pilot (valid, exploratory)

One directory per task and intervention (`scale` 0.5, `smooth` 0.7), b = 0.2 and 0.3, base seed
202612281, monitor M_G, treatment probability 0.5. Same columns as `v02/` plus the monitor's
(`monitor_decided`, `monitor_risk`, `monitor_flag`, `treated`, `intervention`,
`intervention_param`, `decision_step`, `monitor_task`, `monitor_model`). `_code.sha256` and
`_run.txt` as in `v03a/`. Hashes: `pilot_sha256.txt`. Summary:
`python analysis/v03b_pilot_summary.py data/v03b_pilot`.

## `v03a/`: replicate R4 (valid)

Collected for v0.3a after its pre-registration (commit `3d7dcc2`), with the same simulation
code, tasks, levels and episode counts as v0.2 and base seed 202612234. Same layout and columns
as `v02/`. For each file, `_code.sha256` holds the code hashes and `_run.txt` the replicate,
seed and freeze commit (node names and job IDs removed); `analysis/v03a_confirmatory.py`
checks both. Hashes: `R4_sha256.txt`.

## `v02/`: the v0.2 collections (valid)

The banner above does not apply here. These files were collected with the
corrected transmission model and without the leftover wrapper, and every row
passed the integrity checks in `analysis/v02_prepare.py`.

- `v02_<REP>_<task>/b<value>.csv`: one file per replicate (R1 fit, R2
  validate, R3 confirmatory), task (`scene3`, `scene4`, `livingroom2`) and
  backlash level (0, 1e-4, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5 rad), with about
  104 episodes each. 7,486 episodes in all.
- `collection_log.csv`: task string, base seed, episodes requested and, for R3,
  the freeze commit each file was collected under.
- `code_sha256.txt`: hashes of `degradation_injection.py` and of the GR00T
  `rollout_policy.py` used for every file. They are the same for all 72.
- `R1R2_sha256.txt` was committed with the freeze, before R3 existed.
  `R3_sha256.txt` was added with the results. Check them with
  `cd data/v02 && sha256sum -c R1R2_sha256.txt R3_sha256.txt`.

Columns beyond the v0.1.1 set:

| Column | Meaning |
|---|---|
| `reset_seed` | seed of the sub-environment's first reset (empty for later episodes) |
| `reversal_count_phys`, `reversal_rate_phys`, `contact_ratio_phys` | transmission statistics counted on every physics step; the v0.2 analysis uses these |
| `reversal_count`, `reversal_rate`, `contact_ratio` | the same statistics counted once per control step, as in v0.1.1 |
| `adapter_time_per_step`, `adapter_calls_per_step` | self-check: must be 0.05 s and 25 |
| `ee_path_length`, `ee_path_length_cumulative` | per-step mean and total end-effector path |

Each also has `prefix50_`, `prefix100_` and `prefix200_` versions computed over
the first K control steps.

One row per episode, written by `TransmissionEnvWrapper` at the end of each
episode. All files are plain numeric CSVs.

Files are kept exactly as logged. `analysis/reproduce_all.sh` regenerates the
(withdrawn) v0.1.1 numbers from `raw/`.

**Known logging error, corrected at analysis time.** In every file except
`libero_diag_scene4_replicate3_FINAL_v2.csv`, the column `ee_path_length`
holds the *cumulative* end-effector path (≈1.5 m per episode) instead of the
per-step mean the feature is defined as (≈0.005 m), because those runs used an
outdated copy of the wrapper. `analysis/fix_ee_path_length.py` converts it
exactly (`cumulative / (n_steps − 1)`) into `data/corrected/`, which is what
the v0.1.1 numbers used. Run on these files as logged, the pipeline reproduces
the pre-correction draft numbers exactly (`results/as_logged/`).

## `raw/`: everything the v0.1.1 analysis used

| File | Role in v0.1.1 | Episodes |
|---|---|---|
| `libero_diag_scene3_v4_fixed.csv` | Replicate 1 (fit), SCENE3 | 432 |
| `libero_diag_scene4_v4_fixed.csv` | Replicate 1 (fit), SCENE4 | 432 |
| `libero_diag_scene_livingroom2_v3.csv` | Replicate 1 (fit), LIVING_ROOM2 | 432 |
| `libero_diag_scene3_replicate2.csv` | Replicate 2 (validation), SCENE3 | 432 |
| `libero_diag_scene4_replicate2.csv` | Replicate 2 (validation), SCENE4 | 432 |
| `libero_diag_scene3_replicate3_FINAL.csv` | Replicate 3 (frozen test), SCENE3 | 176 |
| `libero_diag_scene4_replicate3_FINAL_v2.csv` | Replicate 3 (frozen test), SCENE4 | 176 |
| `libero_diag_livingroom2_replicate3_FINAL.csv` | Replicate 3 (frozen test), LIVING_ROOM2 | 176 |
| `libero_diag_scene3_spatial_crosspolicy.csv` | cross-checkpoint transfer (`libero_spatial` policy), SCENE3 | 432 |
| `libero_diag_actionsteps_scene3_v2.csv` | replanning-cadence intervention, SCENE3 | 204 |
| `libero_diag_actionsteps_scene4_v2.csv` | replanning-cadence intervention, SCENE4 | 204 |

Replicates 1–2 use the exploratory grid (8 severities × 54 episodes);
Replicate 3 uses the confirmatory grid (4 severities × 44). The intervention
files hold backlash fixed at 0.01 rad and vary `n_action_steps` over
1, 2, 4, 8, 12, 16 (34 episodes each).

`libero_diag_scene4_replicate3_FINAL_v2.csv` has four extra
`*_ee_path_length_cumulative` columns because it is the only file logged with
the fixed wrapper; it is also how the logging error was found.

## `superseded/`: replaced files, kept so the corrections can be checked

| File | Why it was replaced |
|---|---|
| `libero_diag_scene3_v3_generic.csv`, `libero_diag_scene4_v3_generic.csv` | collected before the `ee_path_length` duration-leak fix ; re-collected as `v4_fixed` |
| `libero_diag_scene4_replicate3_FINAL.csv` | corrupted by a CSV header race between parallel envs: a second header line sits mid-file, which turns `true_success` into strings. `analysis/replicate3_integrity_audit.py` flags it. Re-collected as `_v2` after the file-lock fix. |

## `exploratory/`: early runs, not used for any v0.1.1 number

| File | What it is |
|---|---|
| `libero_diag_scene3_v2.csv`, `libero_diag_scene4_v2.csv` | sweeps before generic motion features were logged (31 columns) |
| `libero_diag_scene3_n100_part1/2.csv`, `libero_diag_scene4_n100.csv`, `libero_diag_scene{3,4}_combined.csv` | larger exploratory sweeps and their concatenations |
| `libero_diag_livingroom2_v3.csv` | partial LIVING_ROOM2 run (54 episodes), superseded by `libero_diag_scene_livingroom2_v3.csv` |
| `libero_diag_task2.csv`, `libero_diag_task2_n50.csv`, `libero_diag_stats.csv` | first sweeps with the old 7-column schema. `task2_n50` switches to the 31-column schema partway through the file, so it needs a tolerant CSV reader. |
| `libero_diag_actionsteps.csv`, `libero_diag_actionsteps_v2.csv`, `libero_diag_actionsteps_scene3_diag.csv`, `libero_diag_actionsteps_scene4.csv`, `libero_diag_actionsteps_scene4_diag.csv` | intervention runs from before `n_action_steps` was written into each row, so the cadence of each episode cannot be recovered from the file |
| `libero_diag_actionsteps_scene4_v2_appended_nominal.csv` | 48 nominal episodes (b = 0, `n_action_steps` = 16) that a later run appended to the end of the SCENE4 intervention file. Split off here because they are not part of the fixed-backlash experiment; including them changes the mediation result (see `docs/development-log.md`). Concatenating this file's rows after `raw/libero_diag_actionsteps_scene4_v2.csv` gives back the original file byte for byte. |

## Columns

| Column | Meaning |
|---|---|
| `backlash_rad` | imposed backlash *b* (rad) = total free-play width (contact at \|δ\| > b/2), same for all 7 joints |
| `true_success` | success flag reported by the environment (not a proxy) |
| `terminated_naturally` | episode ended before the step limit |
| `n_action_steps` | only in the intervention files |
| `n_steps` | control steps in the episode |
| `contact_ratio` | fraction of joint-steps in contact (not inside the gap) |
| `mean_abs_transmitted_torque`, `rms_transmitted_torque` | torque actually reaching the joints |
| `mean_abs_relative_displacement` | mean \|θ_motor − θ_link\| (rad) |
| `reversal_count` | contact-side switches, summed over joints (grows with episode length; not used in models) |
| `reversal_rate` | `reversal_count / n_steps` |
| `mean_action_magnitude` | mean ‖action‖ |
| `action_total_variation` | mean ‖a_t − a_(t−1)‖ |
| `joint_vel_rms` | RMS joint velocity |
| `ee_path_length` | mean end-effector displacement per step (**cumulative in most raw files; see above**) |
| `ee_path_length_cumulative` | total end-effector path (transparency only; not used in models) |
| `prefix{50,100,200}_*` | the same statistics over only the first 50/100/200 steps |

Added in v0.1.2 (not in these v0.1.1 files):

| Column | Meaning |
|---|---|
| `reset_seed` | seed passed to `reset()` for the episode (blank if none) |
| `reversal_count_phys`, `reversal_rate_phys` | contact-side switches counted on every physics step (v0.1.1 counted only end-of-policy-step states) |
| `contact_ratio_phys` | fraction of joint × physics-steps in contact |
| `adapter_time_per_step` | time the motor model integrated per `env.step()`; must equal the control timestep (0.05 s) |
| `adapter_calls_per_step` | adapter calls per `env.step()` (25 in LIBERO) |

Transmission-specific features (M_S): `mean_abs_relative_displacement`,
`reversal_rate`, `contact_ratio`, `mean_abs_transmitted_torque`.
Generic motion features (M_G): `mean_action_magnitude`,
`action_total_variation`, `joint_vel_rms`, `ee_path_length`.

## Per-step traces and videos

Per-step torque traces (`.npz`) and rollout videos are too large for git and
go in GitHub Release assets. Traces and videos recorded with v0.1.1 code show
the timestep bug and are not used; new ones come with collections from the
corrected model.
