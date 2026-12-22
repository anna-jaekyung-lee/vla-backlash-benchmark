# A co-simulated gear-backlash model for LIBERO, with a single-joint hardware rig

[![DOI](https://zenodo.org/badge/github/1472544135.svg)](https://doi.org/10.5281/zenodo.25036796)

A joint-torque backlash model for LIBERO/robosuite with per-episode
diagnostics, a frozen statistical pipeline, and a printed single-joint rig for
measuring backlash on real servos.

**Status:** v0.1.2 · simulation model corrected (see below) · hardware rig build in progress

> **Correction (v0.1.2, 2026-12-22).** All v0.1.1 simulation results are
> withdrawn, including those at b = 0. Two errors affected the data:
>
> 1. The transmission adapter advanced its motor model by the 0.05 s control
>    period on every 0.002 s physics step (robosuite 1.4 calls `robot.control()`
>    25 times per `env.step()`), so every b > 0 run simulated a motor moving 25×
>    too fast. The published logs show this as a step change between b = 0 and
>    b > 0 that does not depend on b (SCENE3 joint-velocity RMS: 0.22 at b = 0,
>    0.36–0.38 for every b from 0.01 to 1.0). Fixed in v0.1.2, with tests that
>    catch it.
> 2. The GR00T evaluation script used for collection still wrapped every
>    environment in an older action-space wear model left over from earlier
>    experiments. Every v0.1.1 episode, b = 0 included, had extra backlash that
>    grew during the episode (median 1.6°, 90th percentile 13.5° by the end).
>    Removed from the evaluation script.
>
> Details and evidence: [`docs/erratum-2026-12.md`](docs/erratum-2026-12.md).
> Unaffected: the frozen analysis pipeline, the outcome-blind first-200-step
> design, and the hardware rig. In the code, b is the total free-play width; the
> v0.1.1 preprint wrongly called it the half-width.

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
  committed. A third collection is analyzed once with the frozen code.
- **Outcome-blind window.** Failed episodes run to the time limit, so
  whole-episode statistics partly encode episode length, which is nearly the
  outcome. The primary analysis uses only the first 200 control steps, which
  every episode reaches.
- **Model ladder.** Held-out AUROC of the imposed severity alone, generic motion
  statistics, transmission state, and all of them together, with bootstrap
  confidence intervals.

The `ee_path_length` feature is logged both as a per-step mean and as a
cumulative sum. Older logs hold only the cumulative value in the main column;
[`analysis/fix_ee_path_length.py`](analysis/fix_ee_path_length.py) converts it
exactly before analysis.

## Repository

```
sim/            transmission model + diagnostics wrapper, regression tests (incl. a robosuite
                integration test), GR00T integration snippet, data-collection scripts,
                timing check (sim/scripts/check_transmission_timing.py)
analysis/       frozen analysis scripts, feature correction, reproduce_all.sh
data/           per-episode diagnostic CSVs from v0.1.1, kept unchanged as the record
                behind the erratum (b > 0 rows were produced by the timestep bug)
hardware/       printed rig v2: STLs + parametric CAD, BOM, build guide, Pico firmware,
                logging + analysis (tested on a simulated rig), pre-registered protocols
docs/           how to collect data, development log, erratum
media/          notes on rollout videos (large files live in GitHub Releases)
```

## Quick start

```bash
pip install -r requirements.txt
pytest sim/tests hardware/tests       # no simulator or hardware needed;
                                      # the robosuite integration test is skipped without robosuite
```

The robosuite integration test and the timing check need robosuite 1.4.0
(Python 3.10): `pip install robosuite==1.4.0 mujoco==2.3.7 "numpy<2"`, then
`python sim/scripts/check_transmission_timing.py`.

Collecting rollouts with GR00T + LIBERO: [`docs/reproduce.md`](docs/reproduce.md).
Building the rig: [`hardware/README.md`](hardware/README.md).

## What went wrong along the way

Several bugs silently invalidated results before they were caught:

- the timestep error above;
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
- [ ] Simulation collections with the corrected model (v0.2)
- [ ] H2: identify the transmission model on hardware, replay simulated torque traces

## Citing

```bibtex
@misc{lee2026vlabacklash,
  author       = {Lee, Jaekyung},
  title        = {vla-backlash-benchmark: A Co-Simulated Gear-Backlash Model for {LIBERO}
                  and a Single-Joint Validation Rig},
  year         = {2026},
  howpublished = {\url{https://github.com/anna-jaekyung-lee/vla-backlash-benchmark}},
  doi          = {10.5281/zenodo.25036796},
  note         = {Version 0.1.2}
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
