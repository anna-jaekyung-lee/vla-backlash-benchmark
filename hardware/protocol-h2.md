# H2: is the simulation's transmission model right for a real geared servo? (pre-registration)

29 December 2026. Pushed in two parts, both before any H2 rig data exist:
1. **This commit** fixes the design and the rule that turns recorded policy episodes into rig
   profiles ([`scripts/replay.py`](scripts/replay.py)), before those episodes are recorded.
2. A **second commit** adds the replay profiles and the analysis code (`analysis/fit_h2.py`, tested
   on the simulated rig) before H2a data are collected, and the current-mode code before H2b.

H2 starts after H1 has met its rig-validity criteria. The setup, exclusion rules and deviation log of
[`protocols.md`](protocols.md) apply unless stated here.

## Why

Every simulated result in this repository runs through one transmission model
([`../sim/degradation_injection.py`](../sim/degradation_injection.py)):

| Part | In the simulation | Measured? |
|---|---|---|
| Motor | inertia 1.0 kg m² and viscous damping 5 N m s/rad, the same on all seven joints | no |
| Gap | a clean dead zone of width b | b is set; the shape is assumed |
| Contact | spring-damper, 5000 N m/rad and 50 N m s/rad | no |
| Link | the Panda joint in MuJoCo: viscous damping 0.1 (0.01 at the wrist) | no |
| Friction | none, on either side | no |

The size of every effect depends on these values: how fast success falls with b in v0.2, and the
compensation gains of v0.3c-v0.5. The compensator was also given the same model it was tested
against. H2 tests the model class on a real servo and measures the numbers that will set the
parameter ranges of a simulation sensitivity analysis afterwards.

**What the rig can tell:** whether the load coasts across the gap or friction stops it; how long
the gap takes to cross after a reversal; whether the motor side needs Coulomb friction.

**What it cannot tell:**
- **Panda-scale values,** such as a link's inertia or a harmonic drive's stiffness. The rig is an
  XL330 (288:1 plastic gears) driving a printed rotor.
- **Panda torques and inertia during replay.** Replayed policy motion reproduces the joint's motion
  pattern only.
- **The contact stiffness of printed parts.** Its transients are shorter than one sample, so the
  fitted k is not interpreted.

H2 tests the model's form and gives ranges, not Panda parameters. The paper will say so.

## Common to H2a and H2b

- **Session.** One assembly session S3 per servo, after H1. It opens with the H1 free-play
  characterization at L0-L3 (`char`), so b is measured for this assembly.
- **Rate.** 500 Hz if the host keeps it (the late-tick rule of `protocols.md`), otherwise 250 Hz,
  recorded per trial.
- **Time alignment, fixed before any model is compared.**
  - The horn angle (through the U2D2) and the rotor angle (through the Pico) are read separately.
    At 45 deg/s, 5 ms of skew is 0.22 deg, a fifth of L1's free play, enough for a friction term
    to absorb it.
  - The skew is estimated per session from that session's training trials. These are samples in
    contact, where the horn has moved at least b + 1 deg past its last turning point.
  - The method: cross-correlate the horn and rotor velocities (lags ±30 ms, peak refined by a
    parabola), fix the skew for the session, and shift the rotor stream by it in every trial.
  - The skew is reported.
- **Statistical units.** Trials on one servo are not independent. Confidence intervals come from a
  bootstrap over servos (3 clusters, 10,000 draws): a drawn servo brings all its trials. With
  three servos the intervals are wide, and they are reported as they come out.
- **L0 (0.4 deg) is reported separately and enters no decision rule.** It spans 4-5 counts of the
  horn encoder (0.088 deg), so resolution sets its error.

## H2a: coupling and load (position mode, rotor on)

The measured horn angle (after alignment) is the input; the model predicts the rotor angle.

- **P**, play operator: the rotor stays still in the gap and moves rigidly with the horn in
  contact. No parameters beyond b.
- **S**, the simulation's class: rotor inertia J (from the weighed masses and the CAD; fixed),
  spring-damper contact (k, c) and viscous load damping v. No Coulomb friction.
- **F**: S plus Coulomb friction T on the rotor (with sticking: the rotor stays at rest while the
  contact torque is below T).

b is the S3 free play of that servo and level. S and F are fitted per servo and level by least
squares on the rotor angle, simulating the rotor forward from the horn angle at 0.1 ms, on the
training trials only.

**Training trials:** chirp (0.2-3 Hz, ±10 deg, 40 s), L0-L3, 2 repetitions.
- The chirp must reach both flanks at every level. Its measured horn peak-to-peak must be at least
  twice the level's free play in 90% of its half-cycles.
- If it falls short at a level, f1 is lowered for that level and the change is logged before any
  H2a analysis.

**Held-out trials:**
- fast triangles (±25 deg at 45 deg/s, 5 cycles), L0-L3, 2 repetitions;
- policy replay (below), 6 profiles at L1, L2 and L3, once each;
- the H3 trials (L2).

**Two primary outcomes, per held-out trial (L1-L3):**
1. **Rotor-angle error:** RMSE of the predicted rotor angle divided by b.
2. **Gap-crossing time error.**
   - The crossing time is measured at each horn turning point whose excursions on both sides are at
     least 2b. It runs from the turning point until the rotor has moved 0.05 deg in the new
     direction beyond its extreme after that point.
   - The same definition is applied to the model's predicted rotor angle.
   - The error is |predicted − measured| / measured, as the median over the trial's reversals.
   - Compensation gains depend on this time, and whole-trajectory error dilutes it with contact
     phases that every model gets right.

**Absolute criterion.** A model class is *adequate* if, pooled over held-out trials at L1-L3, both
of these hold:
- its median rotor-angle error is at most 0.25 b;
- its median crossing-time error is at most 0.25.

S, F and P are each judged against it.

**H2a (friction).** For each primary outcome separately, F improves on S if both of these hold:
- the median over held-out trials of (F's error / S's error) is below 0.8;
- the upper bound of its 95% CI (bootstrap over servos) is below 1.

*Expected:* F improves on S for both outcomes, because the rotor turns in a printed collar.

**Interpretation, fixed now:**

| Result | Reading |
|---|---|
| S adequate, F no better | the simulation's class fits this rig |
| F improves on S and is adequate | the simulation needs Coulomb friction on the load side |
| no class adequate | the class misses something (compliance, servo lag, the collar); reported as such, and the sensitivity ranges are widened accordingly |

**Secondary (no rule):**
- P against F.
- The coast ratio at each reversal of the fast triangles: rotor travel while the horn crosses the
  gap, divided by b. A frictionless load coasts; a stuck one gives 0.
- Results by level, including L0.

### Policy replay profiles (rule fixed here and in `scripts/replay.py`, before recording)

**Recording.** Once, on the cluster, with the code of release v0.5.0, at b = 1e-4, with no
compensation:
- **Policies and tasks:** GR00T N1.7 (seed 202612297) and pi0.5 (seed 202612298); SCENE3, SCENE4,
  LIVING_ROOM2.
- **Episodes:** one episode in one environment each, with the trajectory option on.

**Turning an episode into a profile:**
1. The first episode of each policy and task is used, whatever its outcome; the outcome is
   recorded.
2. The motor-side angle of each joint is taken at the policy rate (20 Hz).
3. The joint with the most reversals is kept. A reversal is a move of at least 0.5 deg back from
   the last extremum; ties go to the lower index.
4. The angle is offset to 0, mirrored if it first moves negative, and interpolated to 1 kHz by
   PCHIP, in real time.
5. If its peak exceeds 120 deg or 180 deg/s, the whole trace is scaled by one factor so both fit.
   The factor is recorded.

The result is 6 profiles, added with their source hashes in the second commit.

## H2b: the motor side (current mode, rotor off), after H2a on all servos

**Setup.** The rotor is removed, leaving the driver only on the horn, and the XL330 runs in
current-control mode.

**Profiles:** square-wave current at 3 amplitudes and a current chirp, 2 repetitions each.

**Model.** The torque constant is not known precisely, so the model is normalized, from measured
current i to horn angle:
- **M0**, the simulation's class: θ'' = g i − a θ'.
- **M1**, with Coulomb friction: θ'' = g i − a θ' − f sign(θ').

Each is fitted on the first repetition and tested on the second.

**H2b.** M1 improves on M0 by the H2a rule, with the RMSE of the horn angle as the outcome.
*Expected: supported* (gearbox friction).

**Secondary.** f/g, the friction as a current, and f/g as a share of the current a typical trial
commands.
- These are XL330 values (288:1 plastic gears). They are not transferred to the Panda; they only
  set the range of motor friction in the sensitivity analysis.

**Safety (current mode has no position limit).** The horn can spin, so these protections are in
place first:
- The servo's current limit is set to the largest planned amplitude.
- Each profile is first run at 10% amplitude.
- Software turns the torque off within one tick if the horn exceeds 360 deg/s or moves more than
  90 deg from where the trial started.
- The cut-off is tested on the simulated rig before any H2b trial.

## Trials per servo (session S3)

| Block | Trials | Approx. time |
|---|---|---|
| Free play (`char`), L0-L3 | 4 | 4 min |
| H2a training (chirp), L0-L3 × 2 | 8 | 6 min |
| H2a held out: triangles L0-L3 × 2, replay 6 × L1-L3 | 26 | 12 min |
| H2b, rotor off (after H2a on all servos) | 16 | 10 min |

**Order:** H2a trials are run in an order randomized with seed 20261229 + 100 × servo, and H2b with
the same plus 1.

## What the results will be used for (fixed now)

- **The simulation model.** The simulation gets Coulomb friction on each side where H2a or H2b
  finds it needed.
- **The sensitivity analysis.** Its plan is written after H2 and before it runs.
  - The measured numbers set its ranges: coast ratio, crossing time, and motor friction as a share
    of the command.
  - The v0.2 degradation and the v0.3c/v0.5 compensation results are re-estimated across those
    ranges, and the paper reports how the effect sizes change.
- **Motor-side compensation.** The v0.6 idea is tried on the rig as an exploratory test: XL330
  encoder and current against the rotor encoder, with real friction.

## Deviation log

| Date | Change | Reason |
|---|---|---|
| | | |
