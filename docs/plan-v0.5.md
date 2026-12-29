# v0.5 plan: does compensation survive realistic sensing?

29 December 2026.

The v0.3c compensator, confirmed with GR00T (R5) and pi0.5 (R6), reads the simulation's motor and
link positions and velocities exactly, every 0.08 ms. A real controller cannot. v0.5 adds the
sensing limits of real hardware (step 1) and then removes the link-side encoder altogether (step 2).
The physics, the gains and the policies stay the same.

## Step 1: realistic sensing

[`sim/compensation_sensing.py`](../sim/compensation_sensing.py). At each controller update the
compensator reads motor and link positions from some time earlier, with noise, quantized to the
encoders' resolution, and estimates velocities by differencing. Two fixed assumptions about the
hardware, set before any policy was run with them:

| Preset | Control rate | Latency | Output encoder | Motor encoder (at the joint) | Noise on output encoder |
|---|---|---|---|---|---|
| `good` | 1 kHz | 1 ms | 14 bit | 12 bit behind 100:1 | 0.2 mrad |
| `poor` | 500 Hz | 4 ms | 12 bit | 12 bit behind 50:1 | 1 mrad |

**Control law, chosen on a scripted motion.** v0.3c's law, run on measured values, turned the noise
of the differenced gap into torque through its damping term: on the scripted robosuite motion it
added path error even at b = 1e-4. Of three candidates, the `robust` law was chosen (no policy, no
task outcome): damping on motor velocity (fine encoder) minus heavily filtered link velocity (coarse
encoder), and a margin so that it acts only when the measured gap is clearly inside the assumed gap,
and not at all when the gap is below the sensors' resolution. Mean end-effector path error, 5 seeds
([`sim/scripts/check_compensation_sensing.py`](../sim/scripts/check_compensation_sensing.py)):

| b | off | exact sensing (v0.3c) | `good` | `poor` | v0.3c's law with `good` sensing |
|---|---|---|---|---|---|
| 1e-4 | 9.5 mm | 9.5 | 9.5 | 9.5 | 15.0 |
| 0.05 | 11.7 | 11.3 | 13.7 | 23.8 | 16.6 |
| 0.1 | 11.1 | 9.4 | 12.7 | 19.1 | 12.7 |
| 0.2 | 15.8 | 10.2 | 9.2 | 11.2 | 16.4 |
| 0.3 | 23.9 | 12.8 | 11.8 | 12.4 | 16.7 |
| 0.5 | 37.8 | 18.7 | 17.2 | 16.9 | 21.2 |

So with realistic sensing the compensator still roughly halves the path error at b ≥ 0.2, but it
adds error at small b, a lot with `poor` sensing (b = 0.05–0.1).

**Pilot (exploratory).** Both policies, the three tasks, b = 1e-4, 0.3, 0.5, four arms: `none`,
`exact` (v0.3c), `good`, `poor`. 100 episodes per job, 72 jobs. Base seeds 202612291 (GR00T) and
202612292 (pi0.5). Read with `python analysis/v05_pilot_summary.py <root>`.

**Rule, written before the pilot.** Go on to a confirmatory run with `good` sensing if, for each
policy, `good` raises success pooled over b = 0.3 and 0.5 (CI lower bound above 0) in at least two
tasks, and at b = 1e-4, pooled over tasks, it does not lower success significantly. Otherwise record
the result and rethink before any confirmatory run. `poor` and the share of `exact`'s gain that
`good` keeps are reported either way.

**Pilot result (29 December 2026): go on.** 72 jobs, 7,344 episodes, all self-checks passed
([`results/v05_pilot/summary.md`](../results/v05_pilot/summary.md)). Gain over no compensation,
pooled over b = 0.3 and 0.5:

| | GR00T: SCENE3 | SCENE4 | LIVING_ROOM2 | pi0.5: SCENE3 | SCENE4 | LIVING_ROOM2 |
|---|---|---|---|---|---|---|
| `exact` | +0.24 | +0.46 | +0.23 | +0.41 | +0.18 | +0.09 |
| `good` | +0.28 | +0.41 | +0.29 | +0.41 | +0.21 | +0.10 |
| `poor` | +0.21 | +0.48 | +0.25 | +0.33 | +0.23 | +0.08 |

Realistic sensing kept the gain: `good` 0.89–1.28 of `exact`'s. At b = 1e-4 no arm changed success
significantly, except `exact` with pi0.5 (−0.027 [−0.055, −0.002]); R6 had already tested that arm
with three times as many episodes and found −0.008. The pilot did not include b = 0.05–0.1, where
the scripted motion showed the sensors adding error; the confirmatory run adds b = 0.1. Step 3 is
pre-registered in [`preregistration-v0.5.md`](preregistration-v0.5.md), before step 2: the sensing
result can be confirmed now, and step 2 needs design work.

## Step 2: without a link-side encoder

Moved to v0.6, after step 3 confirmed the sensing result on its own: [`plan-v0.6.md`](plan-v0.6.md).

Many joints have one encoder, on the motor. Then the gap cannot be measured, only predicted: b is
identified once, by moving the motor slowly back and forth and detecting where it meets each flank
(from motor velocity and current), and the gap is tracked with a model between reversals. Designed
after step 1, on the scripted motion first, with its own pilot.

## Step 3: confirmatory run (realistic sensing)

Replicates R7 (GR00T) and R8 (pi0.5), in [`preregistration-v0.5.md`](preregistration-v0.5.md).
Step 2 gets its own pilot and confirmatory run.

**Result (29 December 2026): both hypotheses supported for both policies.** 24,187 episodes, all
integrity checks passed, analyzed once ([`results/v05_R7R8/summary.md`](../results/v05_R7R8/summary.md)).
`good` sensing raised success over no compensation in all three tasks for each policy (pooled over
tasks, +0.328 for GR00T and +0.262 for pi0.5, against +0.309 and +0.241 with exact sensing) and
passed the safety test (−0.006 and −0.004 at b = 1e-4). At b = 0.1 it did not significantly lower success in
any task, despite the extra path error seen on scripted motion.
