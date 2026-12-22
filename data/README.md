# Data

> **Withdrawn data (see [`../docs/erratum-2026-12.md`](../docs/erratum-2026-12.md)).**
> No row in these files is a valid measurement. Every episode also passed through a
> leftover action-space wear wrapper in the evaluation script, which added backlash that
> grew during the episode. In addition, rows with `backlash_rad > 0` came from a
> transmission model that integrated its motor 25× faster than real time. The files are
> kept unchanged as the record behind the erratum.

`v02/` is separate. It holds the SHA-256 hashes of the v0.2 R1 and R2 files,
committed before R3 was collected ([`../docs/v02-validation-and-freeze.md`](../docs/v02-validation-and-freeze.md)).
The v0.2 data files themselves are published with the v0.2 release.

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
