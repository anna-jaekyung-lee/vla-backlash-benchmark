# Pre-registration: v0.2 simulation collection

Committed before any v0.2 main-collection data exist. Deviations are logged in
[`development-log.md`](development-log.md) with the date and the reason.

## Question

When gear backlash is imposed on a VLA policy, does the execution state the
policy actually produces predict failure better than the imposed backlash value
alone? The primary test uses only the first 200 control steps.

## Pilot (used only to choose the grid and the sample size)

The pilot was run on 22 December 2026 with the corrected code: v0.1.2, with the
leftover wrapper removed. It used 53–54 episodes per condition, 1,294 in total,
and seed 20261222 for every condition. The pilot data are not analyzed for any claim.

| b (rad) | 0 | 1e-4 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 |
|---|---|---|---|---|---|---|---|---|
| SCENE3 success | 0.85 | 0.93 | 0.93 | 0.87 | 0.85 | 0.72 | 0.57 | 0.52 |
| SCENE4 success | 0.91 | 0.89 | 0.94 | 0.91 | 0.93 | 0.93 | 0.65 | 0.35 |
| LIVING_ROOM2 success | 0.91 | 0.91 | 0.87 | 0.92 | 0.87 | 0.91 | 0.74 | 0.41 |

In all three tasks, success is flat up to about 0.05–0.1 rad and falls above
that. The grid below concentrates on the range where it varies.

In the pilot, 57 of 1,294 episodes ended at or before step 200. Of these, 56
were failures.

## Fixed setup

- **Code.** The simulation code is `sim/degradation_injection.py` at v0.1.2
  (sha256 `ced97f2b3f44…`). GR00T's `gr00t/eval/rollout_policy.py` is upstream
  plus the transmission block from `sim/gr00t_integration/` and nothing else
  (the copy used for the pilot has sha256 `10249d325218…`).
  Every collection job refuses to start if `create_eval_env()` applies another
  wrapper. Each output CSV is stored with the hashes of both files.
- **Policy.** GR00T N1.7, checkpoint `GR00T-N1.7-LIBERO/libero_10`.
  `n_action_steps` = 8, `max_episode_steps` = 720, `n_envs` = 5.
- **Tasks (LIBERO-10).**
  - SCENE3: `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it`
  - SCENE4: `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it`
  - LIVING_ROOM2: `LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket`
- **Conditions.** b = 0, 1e-4, 0.05, 0.1, 0.15, 0.2, 0.3 and 0.5 rad. b is the
  total free-play width, with contact at |δ| > b/2.
  - b = 0 bypasses the model. It is collected only to report the nominal
    success rate and is excluded from the model ladder.
  - b = 1e-4 is the reference condition: the model is on, with near-zero
    backlash.
- **Sample size.** 100 episodes are requested per condition, task and
  replicate. With `n_envs` = 5, about 104 are delivered. The ladder therefore
  gets about 730 episodes per task and replicate, from 7 conditions. With the
  pilot's failure rates, that is about 200–230 failures. In v0.1.1, about 430
  test episodes gave ΔAUROC confidence intervals with a half-width of about 0.1.
  Scaling from that, about 730 should give roughly 0.07–0.08.
- **Replicates.** There are three replicates, and each uses one base seed for
  all of its conditions:

  | Replicate | Role | Base seed |
  |---|---|---|
  | R1 | fit | 202612231 |
  | R2 | validate | 202612232 |
  | R3 | confirmatory test | 202612233 |

  R1 and R2 are collected now. R3 is collected only after the freeze commit
  (see "Validation and freeze" below).

## Integrity and analysis population

`analysis/v02_prepare.py` builds the analysis file for each task and replicate.

- It stops if any file has more than one header, a `true_success` that does not
  parse as bool, an `adapter_time_per_step` other than 0.05 s, an
  `adapter_calls_per_step` other than 25, or a `backlash_rad` that does not
  match its file name. A job that fails these checks is rerun with the same
  seed. Rows are never dropped silently.
- It removes b = 0.
- For a window of K steps, it keeps only the episodes still running at step K
  (`n_steps` > K). An episode that ended earlier would let the window encode
  how it ended. Excluded counts are reported for each condition.
- For the transmission state it uses the physics-step statistics
  (`reversal_rate_phys`, `contact_ratio_phys`, `reversal_count_phys`) under the
  column names the frozen scripts read. The policy-step versions are kept, but
  not used in the models.

## Primary comparison

- **Window.** The first 200 control steps, with K = 200.
- **Models.** The `held_out_model_ladder.py` specification: logistic
  regressions.
  - M_B uses severity dummies.
  - M_all uses severity dummies, the generic motion features
    (`mean_action_magnitude`, `action_total_variation`, `joint_vel_rms`,
    `ee_path_length`) and the transmission-state features
    (`mean_abs_relative_displacement`, `reversal_rate`, `contact_ratio`,
    `mean_abs_transmitted_torque`).
- **Fit and test.** Models are fit on R1 and evaluated once on R3, per task.
- **Statistic.** ΔAUROC = AUROC(M_all) − AUROC(M_B), with a 95% CI from the
  script's paired episode-level bootstrap (1000 resamples, seed 0).
- **Decision rule.** For a task, the claim "realized execution state carries
  information about failure beyond the imposed backlash, within the first 200
  steps" is supported if the CI's lower bound is above 0. The claim is supported
  overall if this holds in at least 2 of the 3 tasks. All three tasks are
  reported whatever the outcome, and a null or negative result is reported as
  one.

## Secondary results (reported, no decision rule)

- At K = 200: M_S − M_B, M_all − M_BG and M_all − M_G.
- The full-episode ladder, reported with the caveat that episode length
  partly encodes the outcome.
- Success as a function of b for each task: a logistic regression on log b
  over the ladder conditions, plus b = 0 against b = 1e-4.
- Anything else, such as leave-one-severity-out or cross-checkpoint transfer,
  is labelled exploratory.

## Validation and freeze

R1 is used to fit the models and R2 to check them. Looking at R2 can lead to
changes in features, model specification or preprocessing. Each change is
logged with its reason, and R2 then counts as a validation set, not a test.

Before R3 is collected, the analysis code and its configuration are committed
and pushed. This is the freeze commit. R3 is collected after it and analyzed
once with it.
