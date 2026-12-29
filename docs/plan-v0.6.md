# v0.6 plan: compensation with no link-side encoder

29 December 2026. Written before any policy was run with this compensator.

## Question

The compensator confirmed in v0.3c and v0.4 read the gap between motor and link exactly, and the one
confirmed in v0.5 read it through a motor encoder and a link-side (output) encoder. Many joints have
only the motor encoder. Can the gain survive when the compensator sees only the motor side: its
encoder and its current?

## Design

[`sim/compensation_motor.py`](../sim/compensation_motor.py). In short:

- **Calibration, once per robot.** The motor's inertia and damping are identified on a bench (a
  square-wave torque, least squares). b is identified with the output locked: each motor is swept
  slowly back and forth, a load observer finds each flank as the zero-load intercept of the
  load-position line, and b_hat is the distance between the flanks. With the output free, a
  gravity-loaded link follows the motor and the gap never opens. In this calibration b_hat was
  within 0.5% of b for b >= 0.05 rad with `good` sensors and 1.1% with `poor`.
- **During a run.** A load observer on each motor (60 Hz `good`, 20 Hz `poor`) detects a loaded
  flank. The link estimate is put on a detected flank and otherwise follows a play operator (held
  still in the gap). The control law is v0.3c's with v0.3c's gains, aimed 20% of b_hat short of
  the estimated flank, and off in detected contact; the command closes the rest. Gaps under 0.02
  rad are left alone, so at b = 1e-4 the compensator is off and the run is the uncompensated one
  bit for bit (tested).
- **Sensors.** The v0.5 encoders, rates and latencies. Current sensing: noise 0.5 Nm and gain error
  5% (`good`), 1.5 Nm and 10% (`poor`).

## How it was chosen (scripted motion, no policy)

[`sim/scripts/check_compensation_motor.py`](../sim/scripts/check_compensation_motor.py): mean
end-effector path error (mm) against the robot without backlash, 5 seeds.

| b (rad) | off | exact (v0.3c) | v0.5 `good` | motor | motor, poor |
|---|---|---|---|---|---|
| 1e-4 | 9.5 | 9.5 | 9.5 | 9.5 | 9.5 |
| 0.05 | 11.7 | 11.3 | 13.7 | 14.3 | 19.4 |
| 0.1 | 11.1 | 9.4 | 12.7 | 13.8 | 12.7 |
| 0.2 | 15.8 | 10.2 | 9.2 | 16.0 | 19.7 |
| 0.3 | 23.9 | 12.8 | 11.8 | 16.1 | 16.0 |
| 0.5 | 37.8 | 18.7 | 17.2 | 21.6 | 25.6 |

At b = 0.3 and 0.5 the motor-only compensator removes most of the error that compensation can
remove; at b = 0.05-0.2 it removes none and adds some (3 mm at 0.05-0.1). v0.5 `good` added error at
0.05-0.1 on this motion too, and in the policy runs (R7, R8) it did not lower success at b = 0.1.

The first versions made the path worse than no compensation at every b. In the order found:

1. The observer read a motor accelerating in the gap as a load of 3-5 Nm, from a forward-Euler
   position update and from a nominal motor model 10-20% off. Contacts that were not there moved
   the gap estimate by up to b. A trapezoid update and the identified motor model removed this.
2. The observer's velocity lagged by tens of ms: too late for the damping term, and the motor
   overshot into the flank. The damping term uses the differenced encoder, as in v0.5.
3. A fixed push to finish a crossing, when the estimate said "arrived" without contact, hammered
   the flank.
4. The link keeps moving while the motor crosses (0.01-0.03 rad on average on most joints, more on
   the last wrist joint): the aim is uncertain.
   With the true gap and contact (an oracle run) the law did as well as v0.3c; with the estimates
   it overshot into flanks that had come closer. Stopping short (20% of b_hat) kept most of the
   benefit at b = 0.3 and 0.5; 30% lost most of it, 0% and 10% were worse at small b.

Carrying the link estimate on at a constant velocity (`coast`) fits the true link motion better than
holding it still (2 to 10 times less error per crossing on the joints checked, given the true
velocity), but the velocity could not be estimated well enough from the motor side, and it did worse.

## Pilot (exploratory)

For each policy (GR00T N1.7 and pi0.5), the three tasks, four arms and b = 0.1, 0.3, 0.5, 100
episodes per job (72 jobs, about 7,200 episodes). b = 1e-4 is not run: the motor-only arms are the
uncompensated run there by construction.

| Arm | Compensator |
|---|---|
| `none` | off |
| `exact` | v0.3c, exact sensing |
| `motor` | motor-only, `good` sensors |
| `motor_poor` | motor-only, `poor` sensors |

Base seeds 202612295 (GR00T) and 202612296 (pi0.5). Calibration uses its own fixed seeds, so every
job with the same b and sensors has the same robot. Summary:
[`analysis/v06_pilot_summary.py`](../analysis/v06_pilot_summary.py).

**Rule, written before the pilot.** Go on to a pre-registered confirmatory run with `motor` if, for
each policy, (1) its gain over `none`, pooled over b = 0.3 and 0.5, has a 95% CI above 0 in at
least 2 of 3 tasks, and (2) at b = 0.1, pooled over tasks, it does not lower success significantly.
Otherwise stop, record the result, and rethink before any confirmatory run.

## Pilot result

**29 December 2026: stop.** 72 jobs, 7,343 episodes, all self-checks passed
([`results/v06_pilot/summary.md`](../results/v06_pilot/summary.md)). The calibration found b within
0.5% at every level. Gain over no compensation, pooled over b = 0.3 and 0.5:

| | GR00T: SCENE3 | SCENE4 | LIVING_ROOM2 | pi0.5: SCENE3 | SCENE4 | LIVING_ROOM2 |
|---|---|---|---|---|---|---|
| `exact` | +0.27 | +0.52 | +0.13 | +0.41 | +0.26 | +0.08 |
| `motor` | +0.10 | +0.23 | +0.05 | +0.23 | +0.07 | +0.02 |
| `motor_poor` | +0.01 | +0.27 | +0.12 | +0.14 | +0.14 | +0.05 |

- **The rule was not met.** `motor` kept a significant gain in 2 of 3 tasks for GR00T and 1 of 3 for
  pi0.5, and 25-57% of the gain of `exact`.
- **It hurt GR00T at b = 0.1:** -0.138 [-0.206, -0.068] pooled over tasks, mostly in SCENE3 (success
  0.36 against 0.69). With pi0.5, +0.013 [-0.043, +0.070].
- **`motor` was on more often than `exact`** (26-41% of the time against 17-35%) and pushed 1.2-1.9
  times the torque, as on the scripted motion when the gap estimate was wrong: it pushes when the
  joint is already in contact.
- **`motor_poor` did better than `motor`** at b = 0.1 (GR00T -0.045 [-0.110, +0.021], pi0.5 +0.067
  [+0.015, +0.119]) and in four of the six task cells at b = 0.3-0.5. Its observer is slower (20 Hz
  against 60) and its contact threshold higher, so it reacts less to what may be false contacts.
  This is a hypothesis from a pilot that was not designed to test it; `motor_poor` was not the arm
  the rule was written for, and choosing it now would mean choosing on this data.

No confirmatory run. Compensation that keeps the gain here needs a link-side encoder (v0.5); from
the motor side alone, this design keeps part of it and can cost success where the gap is small.

## Limits known in advance

- Only the compensator is restricted to the motor side. The arm's controller (OSC) and the policy
  still get the link-side joint states, as in every earlier version; a joint with no output
  encoder at all would also feed its controller motor-side positions, which is not modelled.
- The simulated motor is linear: no Coulomb friction or cogging. Friction would hide small loads
  from the observer, so contact detection is easier here than on a real motor. The rig can test
  this.
- b is constant after calibration; wear after calibration is the wrong-b case of v0.3c and v0.4.
- The output can be locked for calibration.
