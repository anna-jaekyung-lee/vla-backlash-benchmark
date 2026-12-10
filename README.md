# Static actuator-health parameters are not enough to evaluate VLA robustness

[![DOI](https://zenodo.org/badge/github/1472544135.svg)](https://doi.org/10.5281/zenodo.25036796)

A co-simulated gear-backlash model for LIBERO, a frozen statistical pipeline
with one-command reproduction, and a printed single-joint rig for validating
it on real servos.

**Preprint:** [`paper/paper.pdf`](paper/paper.pdf) (v0.1.1, Dec 2026)
**Status:** simulation study complete · hardware rig designed, build in progress

---

## The question

Benchmarks that test robot policies under hardware degradation usually pick a
severity value (say, 0.1 rad of backlash), run episodes, and report success
rate against that value. That assumes two episodes at the same severity are
interchangeable.

For a closed-loop VLA policy they are not. The same backlash produces
different *realized* behavior depending on how the policy moves. This project
logs both the imposed severity and the realized execution state of every
episode, and asks which one predicts failure.

## Results

GR00T N1.7 on three LIBERO-10 tasks. Models are fit on one data collection
and evaluated on a confirmatory collection gathered after the analysis
pipeline was frozen.

**1. Success responds to backlash as a step.** Any nonzero backlash drops
success to a task-specific level, and the size of the backlash makes no
measurable difference after that (no detectable dependence in any of nine
collections).

![success vs backlash](paper/figures/fig1_sweep.png)

**2. Execution state predicts failure better than the severity label, even
before any episode has ended.** Failed episodes run to the time limit, so
statistics of a whole episode partly encode its length, which is nearly the
outcome. The strict test therefore uses only the first 200 control steps,
which every episode reaches. There, execution state beats the severity label
by +0.17 and +0.13 AUROC on two of the three tasks (no significant difference
on the third). Over full episodes the gap is larger:

![held-out AUROC by model](paper/figures/fig2_ladder.png)

| Held-out AUROC, full episode (confirmatory replicate) | SCENE3 | SCENE4 | LIVING_ROOM2 |
|---|---|---|---|
| M_B: imposed backlash only | 0.668 | 0.596 | 0.768 |
| M_G: generic motion statistics | 0.865 | 0.931 | 0.930 |
| M_S: transmission state | 0.816 | 0.769 | 0.879 |
| M_all: everything | 0.894 | 0.930 | 0.932 |
| **M_all − M_B** [95% bootstrap CI] | **+0.225** [0.138, 0.317] | **+0.335** [0.237, 0.428] | **+0.163** [0.093, 0.237] |

- Among degraded episodes only, the backlash-only model is at chance
  (AUROC 0.49–0.58); realized-state models stay at 0.78–0.93.
- The advantage holds across two independently fine-tuned checkpoints and on
  backlash levels held out of fitting, where the severity-only model does
  worse than predicting the base rate.

**3. Most of that signal is in generic motion statistics.** Transmission
state on its own beats the severity label in every task, but adds nothing
significant once action magnitude, smoothness and joint/end-effector speed
are in the model: things any robot already logs.

**4. Partway into an episode, not at the start.** With only the first 50
steps, nothing beats the severity label. The advantage appears by step 100
on one task, by step 200 on two, and only over the full episode on the third.

![advantage by window](paper/figures/fig3_prefix.png)

## A correction made before release

Re-running every analysis from the files in this repo turned up a logging
error: most data files store end-effector path length as a cumulative sum,
although the feature had been redefined as a per-step mean. The correction is
exact (per-step = cumulative / (steps − 1)) and is applied by
[`analysis/fix_ee_path_length.py`](analysis/fix_ee_path_length.py) before
analysis. It made the main result stronger, and it removed a claim from the
pre-release draft that the most informative signal family depends on the
task. Raw CSVs are kept exactly as logged. Details are in paper App. B and
[`docs/development-log.md`](docs/development-log.md).

## How backlash is simulated

![architecture](paper/figures/fig0_arch.png)

MuJoCo-level backlash (an extra passive joint per motor) breaks robosuite,
which hard-codes 7 joints for the Panda. So the model runs in Python instead:
it intercepts the torque from robosuite's operational-space controller, passes
it through a virtual motor with a dead zone and a spring-damper contact, and
writes the transmitted torque to the MuJoCo actuators. The policy, the action
space and the robot model are unchanged. Details: paper Sec. 3 and
[`sim/degradation_injection.py`](sim/degradation_injection.py).

## Repository

```
sim/            transmission model + diagnostics wrapper, 17 regression tests,
                GR00T integration snippet, data-collection scripts
analysis/       frozen analysis scripts, feature correction, reproduce_all.sh
data/           per-episode diagnostic CSVs as logged (raw / superseded / exploratory)
results/        every number in the paper, regenerated from data/ (corrected and as-logged)
paper/          LaTeX source, PDF, figures re-rendered from the paper's own plot data
hardware/       printed rig v2: STLs + parametric CAD, BOM, build guide, Pico firmware,
                logging + analysis (tested on a simulated rig), pre-registered protocols
docs/           how to reproduce, development log
media/          rollout videos (large files live in GitHub Releases)
```

## Quick start

```bash
pip install -r requirements.txt
pytest sim/tests hardware/tests       # 26 passed, no simulator or hardware needed
bash analysis/reproduce_all.sh        # ~15 min; writes results/corrected/SUMMARY.md
```

Collecting new rollouts with GR00T + LIBERO: [`docs/reproduce.md`](docs/reproduce.md).
Building the rig: [`hardware/README.md`](hardware/README.md).

## What went wrong along the way

Several bugs silently invalidated results before they were caught: an adapter
that detached itself on every environment reset (a full severity sweep with
zero effect), an outcome-leaking success proxy, a race condition that
corrupted a confirmatory CSV, and the path-length logging error above. Each
is written up in [`docs/development-log.md`](docs/development-log.md) with
how it was found.

## Roadmap

- [x] Transmission model, diagnostics, regression tests
- [x] Exploratory sweeps, validation replicate, frozen confirmatory replicate
- [x] Pre-release re-run of every number; feature correction
- [x] Preprint v0.1
- [x] Rig CAD and BOM; v2 rig with load disk, encoder firmware, logging and analysis scripts
- [ ] Print and fit-check the rig; characterize real backlash (H1)
- [ ] H2: identify the transmission model on hardware, replay sealed sim torque traces
- [ ] H3: fixed-gap reversal intervention (marker or mechanism?)
- [ ] Sim follow-ups: per-joint backlash descriptor, a second policy family

## Citing

```bibtex
@misc{lee2026vlabacklash,
  author       = {Lee, Jaekyung},
  title        = {Static Actuator-Health Parameters Are Insufficient to Characterize
                  Closed-Loop {VLA} Robustness: A Co-Simulated Transmission Benchmark for {LIBERO}},
  year         = {2026},
  howpublished = {\url{https://github.com/anna-jaekyung-lee/vla-backlash-benchmark}},
  doi          = {10.5281/zenodo.25036796},
  note         = {Preprint v0.1.1}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff). Every release is
archived on Zenodo: [10.5281/zenodo.25036796](https://doi.org/10.5281/zenodo.25036796) always
resolves to the latest version; v0.1.1 alone is
[10.5281/zenodo.25036797](https://doi.org/10.5281/zenodo.25036797).

## License

Code: [MIT](LICENSE). Paper, figures, data, docs and hardware designs:
[CC BY 4.0](LICENSE-CC-BY-4.0.md), which permits reuse with attribution.

Built on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[robosuite](https://github.com/ARISE-Initiative/robosuite),
[MuJoCo](https://github.com/google-deepmind/mujoco) and
[NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T); their licenses
apply to those projects and to the GR00T checkpoints.
