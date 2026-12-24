# Erratum: v0.1.1 simulation results (v0.1.1 → v0.1.2)

22 December 2026

> **Update, 28 December 2026.** The simulation results are replaced by v0.2,
> collected with both errors fixed under a pre-registered plan. See the
> [README](../README.md#results-v02) and its comparison with v0.1.1.

**All v0.1.1 simulation results are withdrawn, including those at b = 0.** Two
independent errors affected the data:

1. **Timestep.** The transmission model integrated its virtual motor 25 times
   faster than real time, so no b > 0 run represents the backlash it was
   labelled with. This is fixed in v0.1.2 and covered by new tests.
2. **A leftover wrapper.** Outside this repository, the GR00T evaluation script
   on the cluster still wrapped every environment in an older action-space wear
   model from earlier experiments. Every v0.1.1 episode, including those at
   b = 0, therefore had extra action-space backlash that grew during the
   episode. The wrapper has been removed from the evaluation script.

## Error 1: timestep

`attach_transmission_adapter()` (in `sim/degradation_injection.py`) wraps
robosuite's `robot.control()`. In v0.1.1, every call advanced the virtual motor
by dt = 1 / `control_freq` = 0.05 s.

robosuite 1.4 does not call `robot.control()` once per policy step.
`MujocoEnv.step()` loops over physics steps and calls it on every one of them:
`control_timestep / model_timestep` = 0.05 / 0.002 = **25 calls per
`env.step()`**. Each `env.step()` therefore advanced the motor by 25 × 0.05 s =
1.25 s while MuJoCo advanced the arm by 0.05 s. The 25 internal substeps
(`n_substeps`) only subdivided each 0.05 s call and did not change the total.

The substeps were added after the contact spring diverged "at the 20 Hz control
step" (development log, item 3). That diagnosis assumed one adapter call per
control step, which is where the error came in.

### Evidence

**1. Direct count.** `sim/scripts/check_transmission_timing.py`, robosuite
1.4.0, MuJoCo 2.3.7, Panda, OSC_POSE, Lift task:

```
v0.1.1 (dt = control period): 25 adapter calls and 1.250 s integrated per env.step() (correct: 0.05 s)
fixed  (dt = physics step) : 25 adapter calls and 0.050 s integrated per env.step() (correct: 0.05 s)
```

**2. Effect on the arm.** The same script also applies a fixed scripted motion
for 100 control steps, with no policy. It reports the mean distance between the
end-effector path with the model and the unmodified robot's path (mean ± sd
over 8 seeds):

| b (rad) | v0.1.1 | fixed |
|---|---|---|
| 1e-9 | 64.9 ± 12.7 mm | 9.4 ± 1.4 mm |
| 1e-4 | 65.7 ± 14.6 mm | 9.5 ± 1.4 mm |
| 0.01 | 61.6 ± 10.9 mm | 13.1 ± 1.9 mm |
| 0.05 | 62.6 ± 15.7 mm | 11.1 ± 1.7 mm |
| 0.1 | 58.8 ± 12.3 mm | 10.8 ± 2.0 mm |
| 0.5 | 63.8 ± 11.0 mm | 38.7 ± 8.3 mm |
| 1.0 | 49.0 ± 10.7 mm | 65.9 ± 7.0 mm |

With the bug, the arm is disturbed by the same large amount whatever b is, even
at b = 1e-9. With the fix, the disturbance grows with b.

**3. The published logs show the same signature.** Replicate 1, per-episode
means by imposed backlash:

| Task | joint-velocity RMS, b = 0 | joint-velocity RMS, b = 0.01–1.0 | success, b = 0 | success, b = 0.01–1.0 |
|---|---|---|---|---|
| SCENE3 | 0.217 | 0.362–0.382 | 0.91 | 0.50–0.67 |
| SCENE4 | 0.194 | 0.268–0.299 | 0.85 | 0.56–0.72 |
| LIVING_ROOM2 | 0.234 | 0.343–0.416 | 0.91 | 0.22–0.33 |

The step between b = 0 and every b > 0, with no further dependence on b, is what
the bug produces. This is the pattern v0.1.1 reported as its first result.
Error 2 below acted the same way at every b, so it does not explain the step.

## Error 2: leftover action-space wear wrapper

The repository tells users to add one block to GR00T's `rollout_policy.py`,
inside `get_libero_env_fn()` ([`reproduce.md`](reproduce.md), step 3). The copy
on the cluster also had a line from July–August wear experiments in
`create_eval_env()`, which builds every evaluation environment:

```python
env = DegradationInjectionWrapper(env, WearModel(WearModelConfig(
    initial_backlash_deg=0.0, k_wear=0.3, wear_arrhenius_alpha=0.2772), ...),
    ThermalModel(ThermalModelConfig(heating_rate_c_per_step=0.0)),
    log_path=".../eval_videos/log_h2_sensitivity.csv")
```

This wrapper sits outside the transmission wrapper and acts on the policy's
actions. Each episode starts with zero backlash. On every step the backlash
grows by 0.3 × |action| × |velocity| (in degrees), and a play operator with
that width is applied to the action. Long episodes, which are mostly failures,
accumulate the most.

**Evidence that it was active for all v0.1.1 data:**

- The wrapper writes one row to `log_h2_sensitivity.csv` at the end of every
  episode, and nothing else writes to that file.
- The file's last write was 14 August 2026, 16:25. Every v0.1.1 diagnostic CSV
  was written between 10 August, 15:32 and 13 August, 13:24, inside the period
  the file was being written.
- The file holds 13,430 rows with heating off, which is how the line was
  configured. The 29 diagnostic CSVs hold 9,944 rows, and some of those files
  are concatenations of others.

**Size.** In those 13,430 rows, the backlash at the end of the episode had a
median of 1.6°, a 90th percentile of 13.5° and a maximum of 99.8°.

The line was never part of this repository, and the repository's tests could
not see it. It was found on 22 December 2026, while preparing the corrected
collection, by reading the diff of the cluster's `rollout_policy.py` against
upstream GR00T.

## What is withdrawn

All v0.1.1 simulation results:

- the nominal success at b = 0 (85–91%);
- "success responds to backlash as a step, independent of its size";
- all held-out AUROC results (model ladder, M_all − M_B, the first-200-step
  analysis, degraded-only results);
- cross-checkpoint transfer, leave-one-severity-out, and the replanning-cadence
  and causal-mediation analyses (run at b = 0.01);
- the simulated torque traces saved for hardware H2 replay.

The v0.1.1 preprint, its figures and the results summary are removed from the
repository.

## What is not affected

- The analysis pipeline (`analysis/`), the outcome-blind first-200-step design
  and the `ee_path_length` correction. These are code and design. They were
  correct, but the data they ran on was not.
- The hardware rig, its firmware and scripts, and the H1 and H3 protocols. None
  of them take simulation input.

The logged CSVs stay in `data/` unchanged, as the record behind this erratum.

## Other corrections in v0.1.2

- **Definition of b.** The code treats b as the total free-play width, with
  contact at |δ| > b/2. The preprint called b the half-width; that was wrong.
  The code definition is kept. The hardware levels already use it: 0.02 rad =
  1.15° of total free play.
- **Reversals and contact are counted per physics step.** v0.1.1 looked only at
  the contact state at the end of each policy step, so it missed reversals in
  between. New columns `reversal_count_phys`, `reversal_rate_phys` and
  `contact_ratio_phys` count every physics step. The old columns are kept.
- **Self-check in every log row.** `adapter_time_per_step` and
  `adapter_calls_per_step` record how much time the motor model integrated per
  `env.step()`. The value must equal the control timestep (0.05 s in LIBERO). A
  v0.1.1-style error would now show up in the data itself.
- **Per-episode seed.** `reset_seed` records the seed passed to `reset()`.
- **Checking the evaluation script.** [`reproduce.md`](reproduce.md) now says to
  diff the patched `rollout_policy.py` against upstream GR00T before collecting,
  and to confirm that the transmission block is the only change. The collection
  scripts in `sim/scripts/` refuse to start if `create_eval_env()` still applies
  the old wrapper. They also record the hashes of `rollout_policy.py` and
  `degradation_injection.py` next to each output CSV.
- **Model-on reference condition.** At b = 0 the model is bypassed, so any
  comparison against b = 0 mixes backlash with the effect of the model itself.
  With the fix, b = 1e-4 still moves the end effector by about 9.5 mm from the
  unmodified robot in the check above. Collections use b = 1e-4 as the
  reference, and backlash effects are measured against it.
- **Substeps.** At near-zero backlash, the end-effector paths with 25, 50 and
  100 substeps per physics step agree within about 1 mm, so 25 is kept. At
  larger b, single trajectories are sensitive to tiny perturbations: changing b
  by one part in 10⁹ moves the path by several millimetres. This is the contact
  model's sensitivity, not integration error. Effects must therefore be
  compared as distributions over episodes, which is how the analysis works.
- **Motor inertia** is still one placeholder value (1.0 kg·m²) for all seven
  joints. `TransmissionAdapterConfig.motor_inertia` now documents that it
  accepts a per-joint array.

## Why the tests missed error 1

The old tests called `JointTorqueTransmissionAdapter.step()` directly with
dt = 0.002 s. That is the correct value, but it never went through the path
robosuite actually uses. Two new test files close the gap:

- `sim/tests/test_physics_rate_coupling.py` needs no simulator. It drives the
  adapter through a stand-in for robosuite's `MujocoEnv.step()` loop. It checks
  that 0.05 s is integrated per `env.step()`, that the self-check and seed
  columns are written, and that reversals between policy steps are counted. All
  four tests fail on the v0.1.1 code.
- `sim/tests/test_robosuite_integration.py` uses real robosuite 1.4.0 and is
  skipped if robosuite is not installed. It checks the integrated time, checks
  that the near-zero-backlash error stays under 20 mm (v0.1.1 gives about
  65 mm), and checks that the error at b = 0.5 is more than twice the error at
  b = 1e-4.

## How they were found

Error 1: a code review on 22 December 2026 traced robosuite's call path and
noticed that the joint-velocity statistics in the public logs do not depend on
b. Both findings were reproduced independently before this erratum was written.

Error 2: the same day, while setting up the corrected collection on the
cluster (see above).
