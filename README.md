# A co-simulated gear-backlash model for LIBERO, with a single-joint hardware rig

[![DOI](https://zenodo.org/badge/github/1472544135.svg)](https://doi.org/10.5281/zenodo.25036796)

A joint-torque backlash model for LIBERO/robosuite with per-episode
diagnostics, a frozen statistical pipeline, and a printed single-joint rig for
measuring backlash on real servos.

**Status:** v0.5 · pre-registered simulation results for two policies, with modeled sensors · hardware rig build in progress

> **v0.2 replaces the v0.1.1 simulation results.** Two errors affected the
> v0.1.1 data. The transmission model integrated its motor 25× faster than real
> time, and the evaluation script still wrapped every environment in an older
> action-space wear model. Both were fixed in v0.1.2, and the results below were
> collected again under plans registered before collection. Details of the
> errors: [`docs/erratum-2026-12.md`](docs/erratum-2026-12.md). What changed in
> the findings: [Changes from v0.1.1](#changes-from-v011).

---

## The question

Benchmarks that test robot policies under hardware degradation usually pick a
severity value (say, 0.1 rad of backlash), run episodes, and report success
rate against that value. That assumes two episodes at the same severity are
interchangeable.

For a closed-loop VLA policy that is not guaranteed. The same backlash can
produce different *realized* behavior depending on how the policy moves. This
project logs both the imposed severity and the realized execution state of
every episode, so that the two can be compared as predictors of failure.

## Results (v0.2)

GR00T N1.7 (LIBERO-10 checkpoint) on three LIBERO-10 tasks, at 8 backlash
levels, in three replicates of about 104 episodes per level: 7,486 episodes.
The plan was registered before collection
([`docs/preregistration-v0.2.md`](docs/preregistration-v0.2.md)). Models were
fit on replicate R1 and checked on R2. The analysis was then frozen
([`docs/v02-validation-and-freeze.md`](docs/v02-validation-and-freeze.md)),
and R3 was collected after the freeze and analyzed once.

**1. Success falls gradually with backlash.** It stays at its nominal level up
to b = 0.05 rad and declines beyond that, to 0.36–0.49 at 0.5 rad in R3. The
three replicates agree. Turning the model on with near-zero backlash
(b = 1e-4) changes nothing compared with bypassing it (b = 0): the difference
in success is −0.07 to +0.02 across tasks, and every 95% CI includes 0.

![success vs backlash](docs/figures/v02_success_vs_b.png)

**2. Within the first 200 steps, execution state predicts failure beyond the
imposed backlash.** This is the pre-registered primary test, and it is
supported in all three tasks (the rule required two). The window is the first
200 control steps, because failed episodes run to the time limit and
whole-episode statistics partly encode the outcome. In SCENE3 the CI's lower
bound is just above zero.

| R3, first 200 steps | SCENE3 | SCENE4 | LIVING_ROOM2 |
|---|---|---|---|
| M_B: imposed backlash only | 0.712 | 0.846 | 0.790 |
| M_G: generic motion statistics | 0.723 | 0.915 | 0.867 |
| M_S: transmission state | 0.712 | 0.857 | 0.875 |
| M_all: everything | 0.739 | 0.918 | 0.889 |
| **M_all − M_B** [95% bootstrap CI] | **+0.027** [+0.001, +0.053] | **+0.073** [+0.045, +0.101] | **+0.099** [+0.062, +0.134] |

Held-out AUROC, models fit on R1. CIs from a paired episode-level bootstrap
(1000 resamples).

**3. Most of that signal is in generic motion statistics.** Action magnitude,
smoothness and joint and end-effector speed carry nearly all of it. Those are
things any robot already logs. Transmission state adds information beyond them
only in LIVING_ROOM2 (M_all − M_BG = +0.023 [+0.008, +0.040]); in SCENE3 and
SCENE4 it adds nothing. On its own, it beats the imposed backlash clearly in
LIVING_ROOM2 (+0.085), barely in SCENE4 (+0.011) and not in SCENE3. R2 showed
the same pattern before the freeze.

![ladder](docs/figures/v02_ladder.png)

**4. The advantage builds up during the episode (exploratory).** Using only
the first 50 steps, M_all − M_B is +0.007, +0.014 and +0.015 (significant only
in SCENE4). By 100 steps it is +0.085 in LIVING_ROOM2 and +0.020 in SCENE4, and still
not significant in SCENE3 (+0.007).
This analysis was not pre-registered.

Over full episodes, M_all − M_B is +0.19 to +0.24, but those features partly
encode episode length and therefore the outcome.

All numbers: [`results/v02_R3/summary.md`](results/v02_R3/summary.md).
Validation run (fit R1, test R2): [`results/v02_R2/summary.md`](results/v02_R2/summary.md).

### Changes from v0.1.1

| v0.1.1 claim | v0.2 |
|---|---|
| Success responds to backlash as a step; its size makes no difference. | Not reproduced. The step came from the timestep error. Success declines gradually beyond about 0.05 rad. |
| In the first 200 steps, execution state beats the severity label by +0.17 and +0.13 AUROC on two of three tasks. | Holds in direction and now in all three tasks, with smaller gains (+0.03 to +0.10). The imposed value alone now predicts more in SCENE3 and SCENE4 (full-episode AUROC 0.70 and 0.80, against 0.67 and 0.60 in v0.1.1), because success depends on the size of the backlash. |
| Among degraded episodes, the backlash-only model is at chance (AUROC 0.49–0.58). | Not reproduced. With b = 0 excluded, it reaches 0.71–0.85 in the first 200 steps. |
| Most of the signal is in generic motion statistics. | Holds. |
| Transmission state adds nothing significant once generic motion is in the model. | Holds in SCENE3 and SCENE4. In LIVING_ROOM2 it adds +0.023. |
| Transmission state alone beats the severity label in every task. | Only clearly in LIVING_ROOM2. |
| Nothing beats the severity label with 50 steps; the advantage appears later. | Similar, and exploratory: small or none at 50 steps, larger by 200. |
| The advantage holds across two checkpoints and on backlash levels held out of fitting. | Not repeated in v0.2. No claim. |

## Results (v0.3a): an early-failure monitor

Can the first 200 steps be used to flag episodes that are going to fail? Monitors were fit on
all v0.2 data (R1–R3) and frozen. A new replicate, R4 (2,496 episodes; 2,138 with b > 0 still running at step 200), was then collected and
analyzed once ([pre-registration and addendum](docs/preregistration-v0.3a.md)). Each monitor
flags the 20% of episodes with the highest predicted risk at step 200. The table gives the share
of failures it catches.

| R4, flag 20% at step 200 | SCENE3 | SCENE4 | LIVING_ROOM2 |
|---|---|---|---|
| Random | 0.20 | 0.20 | 0.20 |
| Imposed backlash level (M_B) | 0.30 | 0.54 | 0.55 |
| **Motion statistics only (M_G, H2)** | 0.33 | **0.81** | **0.71** |
| Motion + transmission statistics (M_GS, H1) | 0.34 | 0.81 | 0.73 |
| Motor–link displacement only (M_D) | 0.29 | 0.56 | 0.48 |

- **A monitor built from data any robot logs works in two of three tasks** (H2, supported).
  Using only action magnitude and smoothness, joint speed and end-effector speed, it catches
  0.81 and 0.71 of failures, against 0.54 and 0.55 when flagging by the imposed backlash
  (differences +0.27 [+0.19, +0.34] and +0.16 [+0.08, +0.23]). It also ranks failures inside a
  single backlash level (within-level AUROC 0.84 and 0.77). In SCENE3 it does no better than
  the backlash level, as predicted.
- **Transmission statistics add little** (H1, supported in the same two tasks). The one that
  matters, the motor–link displacement, is almost the backlash value itself: on its own it does
  about as well as the backlash level. On a real robot it would also need encoders on both sides
  of the gear.
- **The frozen threshold transfers.** Set on R1–R3 to flag 20%, it flagged 18–21% of R4.

Detecting a failure is not preventing it. In an exploratory pilot (v0.3b), acting on the flag by
slowing the arm or smoothing its commands did not rescue flagged episodes, and often lowered
success on unflagged ones ([pilot result](docs/plan-v0.3.md#v03b-does-acting-on-the-monitor-help)).
All v0.3a numbers: [`results/v03a_R4/summary.md`](results/v03a_R4/summary.md).

## Results (v0.3c): compensating backlash below the policy

Can the loss of success be recovered without touching the policy? A compensator inside the
transmission adds motor torque while a joint is in the gap, so that the gears engage sooner
after a reversal ([`sim/compensation.py`](sim/compensation.py)). Its gains were set on a scripted
motion, without the policy or any task outcome. After a pilot, the test was
[pre-registered](docs/preregistration-v0.3c.md), and a new replicate, R5 (10,989 episodes), was
collected and analyzed once.

![success with and without compensation](docs/figures/v03c_compensation.png)

| R5, success pooled over b = 0.2, 0.3, 0.5 | SCENE3 | SCENE4 | LIVING_ROOM2 |
|---|---|---|---|
| No compensation | 0.58 | 0.55 | 0.60 |
| Compensated, told the true b | 0.81 | 0.90 | 0.80 |
| **Difference** [95% CI] | **+0.225** [+0.175, +0.275] | **+0.349** [+0.302, +0.394] | **+0.194** [+0.143, +0.243] |
| Difference, told 0.7 b (secondary) | +0.060 [+0.006, +0.115] | +0.194 [+0.140, +0.245] | +0.077 [+0.023, +0.130] |
| Difference, told 1.3 b (secondary) | +0.015 [−0.040, +0.070] | +0.207 [+0.154, +0.258] | +0.074 [+0.020, +0.127] |

- **Compensation raises success in all three tasks** (primary test, supported; the rule required
  two). It narrows the loss but does not remove it: at b = 0.5 success is 0.71–0.89, against
  0.94–0.97 at b = 1e-4 without compensation.
- **It costs little when there is almost no backlash** (safety test, passed). At b = 1e-4, pooled
  over tasks, the difference is −0.011 [−0.030, +0.008], inside the registered 5-point margin.
  By task (secondary) it is 0.00 in SCENE3 and LIVING_ROOM2 and −0.035 [−0.066, −0.005] in SCENE4,
  so a small cost there is likely.
- **It depends on knowing b.** With b wrong by 30% either way, SCENE4 keeps a bit over half of
  the gain, LIVING_ROOM2 about 40%, and SCENE3 a quarter or less. In SCENE3
  at b = 0.5, a compensator told 1.3 b did worse than none (0.41 against 0.52).

This is an idealized compensator: it reads motor and link positions without noise or delay, in the
same model that produces the backlash. Whether it works on a real joint is a hardware question.
All numbers: [`results/v03c_R5/summary.md`](results/v03c_R5/summary.md).

## How backlash is simulated

![architecture](docs/figures/architecture.png)

MuJoCo-level backlash (an extra passive joint per motor) breaks robosuite,
which hard-codes 7 joints for the Panda. So the model runs in Python instead.
On every physics step, it intercepts the torque from robosuite's
operational-space controller, passes it through a virtual motor with a dead
zone and a spring-damper contact, and writes the transmitted torque to the
MuJoCo actuators. The policy, the action space and the robot model are
unchanged. Details: [`sim/degradation_injection.py`](sim/degradation_injection.py).

Every logged episode records `adapter_time_per_step`, the time the motor model
integrated per `env.step()`. It must equal the control timestep (0.05 s in
LIBERO), so a timing error like v0.1.1's shows up in the data itself.

Since b = 0 bypasses the model entirely, collections include b = 1e-4 ("model
on, near-zero backlash") as the reference condition, and backlash effects are
measured against it.

## Analysis design

- **Fit, validate, freeze, test.** Models are fit on one collection and checked
  on a second. Feature definitions, model specs and analysis code are then
  committed. A third collection is analyzed once with the frozen code. For v0.2,
  the registration (commit `7fb61eb`, [`docs/preregistration-v0.2.md`](docs/preregistration-v0.2.md))
  and the freeze (commit `1551e0a`) were pushed before the collections they govern, and every R3 data
  file records the freeze commit ([`data/v02/collection_log.csv`](data/v02/collection_log.csv)).
- **Outcome-blind window.** Failed episodes run to the time limit, so
  whole-episode statistics partly encode episode length, which is nearly the
  outcome. The primary analysis uses only the first 200 control steps, and
  only episodes still running at step 200.
- **Model ladder.** Held-out AUROC of the imposed severity alone, generic motion
  statistics, transmission state, and all of them together, with bootstrap
  confidence intervals.

The `ee_path_length` feature is logged both as a per-step mean and as a
cumulative sum. Older logs hold only the cumulative value in the main column;
[`analysis/fix_ee_path_length.py`](analysis/fix_ee_path_length.py) converts it
exactly before analysis.

## Results (v0.4): the same compensation with a second policy

Does compensation depend on the policy? The same compensator, with the gains set for v0.3c and not
retuned, was run with pi0.5 (openpi's `pi05_libero` checkpoint) in the same environment and backlash
model. After a nominal check (0.904 over the ten LIBERO-10 tasks without backlash) and a pilot, the
test was [pre-registered](docs/preregistration-v0.4.md) with the v0.3c design and rules unchanged,
and a new replicate, R6 (10,800 episodes), was collected and analyzed once.

![compensation with GR00T and pi0.5](docs/figures/v04_two_policies.png)

| R6 (pi0.5), success pooled over b = 0.2, 0.3, 0.5 | SCENE3 | SCENE4 | LIVING_ROOM2 |
|---|---|---|---|
| No compensation | 0.51 | 0.81 | 0.90 |
| Compensated, told the true b | 0.85 | 0.97 | 0.97 |
| **Difference** [95% CI] | **+0.342** [+0.291, +0.390] | **+0.162** [+0.128, +0.196] | **+0.068** [+0.040, +0.098] |
| Difference, told 0.7 b (secondary) | +0.203 [+0.149, +0.256] | +0.065 [+0.024, +0.106] | +0.043 [+0.013, +0.075] |
| Difference, told 1.3 b (secondary) | +0.197 [+0.142, +0.250] | +0.087 [+0.047, +0.126] | +0.052 [+0.022, +0.082] |
| GR00T (R5), difference, for comparison | +0.225 | +0.349 | +0.194 |

- **Compensation helps pi0.5 in all three tasks** (primary test, supported; the rule required two),
  with gains that were never tuned on it.
- **How much it helps follows how much is lost.** pi0.5 loses less than GR00T to backlash in SCENE4
  and LIVING_ROOM2, mostly at b = 0.5, so there is less to recover; in SCENE4 compensation brings
  success at b = 0.5 from 0.63 to 0.985. Both policies lose a lot in SCENE3, and both recover a lot.
- **No measurable cost at near-zero backlash** (safety test, passed): −0.008 [−0.020, +0.003],
  pooled over tasks.
- **Sensitivity to a wrong b depends on the policy.** For pi0.5, a compensator told 0.7 b or 1.3 b
  kept 40–76% of the gain and beat no compensation in every task. For GR00T in SCENE3, told 1.3 b,
  it kept none.

The comparison between policies is descriptive: pi0.5 executes 5 actions per chunk and GR00T 8, and
pi0.5 starts each episode with 10 idle steps. The compensator is the same idealized one as in v0.3c.
All numbers: [`results/v04_R6/summary.md`](results/v04_R6/summary.md).

## Results (v0.5): compensation with realistic sensing

The compensator in v0.3c and v0.4 read the simulation's motor and link angles exactly. In v0.5 it
reads them through modeled sensors ([`sim/compensation_sensing.py`](sim/compensation_sensing.py)):
`good` has a 14-bit link encoder with noise, a 12-bit motor encoder behind the 100:1 gear, 1 ms of
latency, a 1 kHz loop and velocities from differencing; `poor` has coarser, noisier encoders, 4 ms
of latency and a 500 Hz loop. With noisy readings the v0.3c law turned noise into torque, so a
revised law was chosen on scripted motion before any policy ran ([plan](docs/plan-v0.5.md)). After a
pilot (7,344 episodes), the test was [pre-registered](docs/preregistration-v0.5.md) and two new
replicates were collected and analyzed once: R7 (GR00T, 12,187 episodes) and R8 (pi0.5, 12,000).

![compensation with modeled sensors, GR00T and pi0.5](docs/figures/v05_sensing.png)

| Success pooled over b = 0.3, 0.5 | No compensation | Compensated, `good` sensing | **Difference** [95% CI] | `good` minus `exact` (secondary) |
|---|---|---|---|---|
| GR00T, SCENE3 | 0.515 | 0.811 | **+0.296** [+0.233, +0.356] | +0.051 [−0.005, +0.107] |
| GR00T, SCENE4 | 0.419 | 0.870 | **+0.451** [+0.391, +0.506] | −0.010 [−0.056, +0.036] |
| GR00T, LIVING_ROOM2 | 0.537 | 0.775 | **+0.238** [+0.173, +0.299] | +0.018 [−0.040, +0.076] |
| pi0.5, SCENE3 | 0.475 | 0.877 | **+0.402** [+0.342, +0.459] | +0.040 [−0.009, +0.089] |
| pi0.5, SCENE4 | 0.690 | 0.973 | **+0.283** [+0.234, +0.331] | +0.005 [−0.020, +0.030] |
| pi0.5, LIVING_ROOM2 | 0.873 | 0.973 | **+0.100** [+0.064, +0.138] | +0.018 [−0.009, +0.045] |

- **Modeled sensors kept the gain, for both policies and in all three tasks** (primary test supported
  3 of 3 for each; the rule required two). Pooled over tasks, `good` sensing raised success by +0.328
  [+0.292, +0.363] for GR00T and +0.262 [+0.232, +0.291] for pi0.5; with exact sensing, +0.309 and
  +0.241.
- **The sensors cost nothing measurable.** `good` minus `exact` ranged from −0.010 to +0.051, every
  CI including 0. `poor` sensing also kept the gain: +0.326 [+0.290, +0.361] (GR00T) and +0.239
  [+0.208, +0.270] (pi0.5), pooled.
- **No measurable cost at near-zero backlash** (safety test passed for both): −0.006 [−0.024, +0.012]
  for GR00T and −0.004 [−0.015, +0.007] for pi0.5.
- **No measurable harm from `good` sensing at b = 0.1**, the level the pilot skipped and where the sensors added path error on
  scripted motion. Pooled over tasks `good` still helped, +0.051 [+0.016, +0.086] (GR00T) and +0.068
  [+0.040, +0.098] (pi0.5), mostly from SCENE3. Of the 72 secondary contrasts against no
  compensation, one had a CI below 0: pi0.5, `poor`, LIVING_ROOM2 at b = 0.1, −0.025
  [−0.057, −0.001].

The sensors are modeled, not measured, and the compensator is still told b. The next step removes
the link-side encoder. All numbers: [`results/v05_R7R8/summary.md`](results/v05_R7R8/summary.md).

**What the compensation results do not show.** In v0.3c to v0.5 the compensator is tested against
the transmission model it was built on: a clean dead zone of known width, a frictionless motor, and
motor inertia (1.0 kg m² on every joint), contact stiffness and damping that were set, not measured.
Closing a gap quickly in that model is expected to recover success, for any policy, so the gains
show that the mechanism works in this model, and their size depends on those values. Backlash
compensation itself is an old topic in control (e.g. Nordin and Gutman, Automatica 2002). Measuring
real backlash and friction on a servo (H1, H2) and redoing the estimates across the measured ranges
comes before any claim about their size.

## Repository

```
sim/            transmission model + diagnostics wrapper, regression tests (incl. a robosuite
                integration test), GR00T integration snippet, data-collection scripts,
                timing check (sim/scripts/check_transmission_timing.py)
analysis/       frozen analysis scripts, v0.2 runner (v02_confirmatory.py) and figures
                (plot_v02.py), feature correction, reproduce_all.sh for v0.1.1
data/           v02/: the v0.2 per-episode CSVs, hashes and collection log; v03a/, v03c_R5/:
                the v0.3 confirmatory replicates; v03b_pilot/, v03c_pilot/: exploratory pilots;
                v04_*: pi0.5 nominal check, pilot and confirmatory replicate R6; v05_*: sensing pilot
                and confirmatory replicates R7 (GR00T) and R8 (pi0.5); v06_pilot/: motor-only pilot;
                everything else: the v0.1.1 CSVs, kept unchanged as the record behind the erratum
results/        v02_R3/, v03a_R4/, v03c_R5/, v04_R6/, v05_R7R8/: confirmatory analysis output; v02_R2/:
                validation run; v03b_pilot/, v03c_pilot/, v04_pi05_*, v05_pilot/, v06_pilot/: nominal
                check and pilot summaries
models/         frozen v0.3a monitors
hardware/       printed rig v2: STLs + parametric CAD, BOM, build guide, Pico firmware,
                logging + analysis (tested on a simulated rig), pre-registered protocols
docs/           pre-registration, validation and freeze record, how to collect data,
                development log, erratum
media/          notes on rollout videos (large files live in GitHub Releases)
```

## Quick start

```bash
pip install -r requirements.txt
pytest sim/tests hardware/tests analysis/tests   # no simulator or hardware needed;
                                      # the robosuite integration test is skipped without robosuite
```

The robosuite integration test and the timing check need robosuite 1.4.0
(Python 3.10): `pip install robosuite==1.4.0 mujoco==2.3.7 "numpy<2"`, then
`python sim/scripts/check_transmission_timing.py`.

Reproducing the v0.2 results from the data in this repository (CPU only, about
15 minutes; output identical to `results/v02_R3/`):

```bash
python analysis/v02_confirmatory.py data/v02 --fit R1 --test R3
python analysis/plot_v02.py
```

Reproducing v0.3a (a few seconds; output identical to `results/v03a_R4/`):

```bash
python analysis/v03a_confirmatory.py data/v03a
```

Reproducing v0.3c (a few seconds; output identical to `results/v03c_R5/`):

```bash
python analysis/v03c_confirmatory.py data/v03c_R5
python analysis/plot_v03c.py
```

Reproducing v0.4 (a few seconds; output identical to `results/v04_R6/`):

```bash
python analysis/v04_confirmatory.py data/v04_R6
python analysis/plot_v04.py
```

Reproducing v0.5 (a few seconds; output identical to `results/v05_R7R8/`):

```bash
python analysis/v05_confirmatory.py data/v05_R7R8
python analysis/plot_v05.py
```

Collecting rollouts with GR00T + LIBERO: [`docs/reproduce.md`](docs/reproduce.md); with pi0.5:
[`sim/pi05_integration/`](sim/pi05_integration/) and [`docs/plan-v0.4.md`](docs/plan-v0.4.md).
Building the rig: [`hardware/README.md`](hardware/README.md).

## What went wrong along the way

Several bugs silently invalidated results before they were caught:

- the timestep error and the leftover wrapper described in the erratum;
- an adapter that detached itself on every environment reset, so a full
  severity sweep had zero effect;
- an outcome-leaking success proxy;
- a race condition that corrupted a confirmatory CSV;
- a path-length logging error.

Each is written up in [`docs/development-log.md`](docs/development-log.md) with
how it was found.

## Roadmap

- [x] Transmission model, diagnostics, regression tests
- [x] Frozen analysis pipeline with outcome-blind window
- [x] Rig CAD and BOM; v2 rig with load disk, encoder firmware, logging and analysis scripts
- [x] v0.1.2: physics-rate coupling fix, integration tests, per-step self-check in the logs
- [ ] Print and fit-check the rig; characterize real backlash (H1)
- [ ] H3: fixed-gap reversal intervention (marker or mechanism?)
- [x] v0.2: pre-registered simulation collections with the corrected model
- [x] v0.3a: early-failure monitors on the first 200 steps (motion only, and motion +
      transmission state), confirmed on a new replicate ([pre-registration](docs/preregistration-v0.3a.md))
- [x] v0.3b pilot: randomized intervention on flagged episodes; neither intervention helped,
      so no confirmatory run ([result](docs/plan-v0.3.md#v03b-does-acting-on-the-monitor-help))
- [x] v0.3c: backlash compensation in the transmission, confirmed on a new replicate
      ([pre-registration](docs/preregistration-v0.3c.md))
- [x] v0.4: the compensation result holds for pi0.5, confirmed on a new replicate
      ([pre-registration](docs/preregistration-v0.4.md))
- [x] v0.5: compensation with modeled encoders, latency and loop rate keeps the gain for both
      policies, confirmed on new replicates ([pre-registration](docs/preregistration-v0.5.md))
- [x] v0.6 pilot: compensation without a link-side encoder (motor encoder and current only; b
      identified with the output locked) kept 25-57% of the gain and hurt GR00T at b = 0.1, so no
      confirmatory run ([result](docs/plan-v0.6.md#pilot-result))
- [ ] Next, in order: H1 on the rig; H2, the transmission model against a real servo
      ([pre-registration](hardware/protocol-h2.md)); a simulation sensitivity analysis over the
      measured ranges; then the paper
- [ ] On hold until then: all ten LIBERO-10 tasks; a comparison with published failure detectors

v0.3 plan and pilots: [`docs/plan-v0.3.md`](docs/plan-v0.3.md).

## Citing

```bibtex
@misc{lee2026vlabacklash,
  author       = {Lee, Jaekyung},
  title        = {vla-backlash-benchmark: A Co-Simulated Gear-Backlash Model for {LIBERO}
                  and a Single-Joint Validation Rig},
  year         = {2026},
  howpublished = {\url{https://github.com/anna-jaekyung-lee/vla-backlash-benchmark}},
  doi          = {10.5281/zenodo.25036796},
  note         = {Version 0.4.0}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff). Every release is
archived on Zenodo; [10.5281/zenodo.25036796](https://doi.org/10.5281/zenodo.25036796) always
resolves to the latest version.

## License

Code: [MIT](LICENSE). Figures, data, docs and hardware designs:
[CC BY 4.0](LICENSE-CC-BY-4.0.md), which permits reuse with attribution.

Built on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[robosuite](https://github.com/ARISE-Initiative/robosuite),
[MuJoCo](https://github.com/google-deepmind/mujoco) and
[NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T); their licenses
apply to those projects and to the GR00T checkpoints.
