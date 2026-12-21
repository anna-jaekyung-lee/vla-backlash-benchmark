# Pre-registered hardware experiments (v2, December 2026)

Written and pushed **before any hardware data exists**, so the results keep confirmatory status;
the git history is the timestamp. Any change after data collection starts goes in the deviation
log at the bottom, with a date and a reason. Scripts, randomization seeds, outcomes and analyses
named here are the ones in `hardware/scripts/` and `hardware/analysis/analyze_rig.py` at the
commit that adds this file.

## Setup common to all experiments

- Rig v2 (`hardware/cad/`), one XL330-M288-T at a time, 5 V supply, servo in extended-position
  mode at 1 Mbps, control and logging at 100 Hz (50 Hz if the host cannot keep 100 Hz; the rate is
  recorded per trial).
- Measured per sample: servo position (horn side, 4096 counts/turn), servo velocity and current,
  rotor angle from the MT6835 (load side, 2²¹ counts/turn), encoder status bits and CRC.
- The rotor is always seated on the + flank before a profile starts (approach from 5° below).
- "Free play" is measured, never assumed: the designed levels (0.4, 1.15, 2.86, 5.73°) are labels.
- Load: 8 M8 nuts in the disk ("nuts8") unless stated. Rotor mass and nut masses are weighed and
  recorded once, so the load inertia can be computed.
- A trial is **excluded and re-run** only if one of these holds:
  - its pre-check failed (supply outside 4.5-5.5 V, servo hardware error, encoder weak-field or
    under-voltage bit);
  - more than 5% of control ticks were late;
  - more than 1% of encoder frames failed the CRC;
  - the encoder/servo scale fell outside 0.95-1.05.

  Every exclusion is listed in the results with its reason. No other trial is dropped.
- Session S0 is bring-up and is never analyzed.

## H1: does the rig produce the designed backlash, repeatably?

**Design.** Each of the 3 servos, 2 assembly sessions (S1, S2). Between sessions the rig is fully
taken apart: deck off, rotor off, driver unscrewed from the horn, clamp plate off, servo out. Then
it is reassembled and `find_home.py` is re-run. Per session (`run_plan.py h1`):
1. encoder linearity: one slow pass of 400° forward and back at 20°/s (level L2);
2. free-play characterization at L0-L3 in a randomized order
   (seed 20261210 + 100 × servo + session number): a triangle between -25° and +25° at 10°/s,
   5 cycles (9 reversals).

**Outcomes.**
- Free play per trial: the difference between the median of (servo - load) while moving + and
  while moving -, using only samples at least 8° past each reversal (plateau method). A
  lost-motion-at-reversal estimate is reported as a cross-check.
- Reassembly repeatability per level: SD from the S1-S2 differences.
- Servo-to-servo SD per level.
- Encoder linearity: residual after a linear fit (peak-to-peak, 1st and 2nd harmonic).

**Rig-validity criteria** (all must hold before H3 data count as confirmatory):
1. Free play increases monotonically from L0 to L3 for every servo and session.
2. The L3 - L2 difference exceeds 4 × the reassembly repeatability SD.
3. Encoder residual peak-to-peak below 0.5°.

If a criterion fails, the rig is fixed (logged as a deviation) and H1 is repeated.

## H3: does reversal count degrade transmission at matched motion vigor?

**Question.** Does the number of direction reversals degrade transmission when total travel,
duration and speed are held exactly equal? The v0.1.1 simulation analysis that first raised this
was withdrawn (timestep bug, `docs/erratum-2026-12.md`; amended 2026-12-22, before any rig data);
the question stands on its own on the rig, and the design below is unchanged.

**Design.** Each of the 3 servos, level L2, 8 nuts (`run_plan.py h3`). Reversal schedules with
K = 4, 16, 48 equal segments (3, 15, 47 reversals), oscillating between ±L/2 (L = 480° / K). Total
commanded travel is 480° in every trial. Speeds are 15°/s (duration 32 s) and 45°/s (11 s), with the
same corner rounding (0.15 s) in every trial. That is 3 schedules × 2 speeds × 5 repetitions = 30
trials per servo, in randomized order (seed 20261210 + 100 × servo + 3).

**Primary outcome.** Load travel deficit: 1 - (load path length) / (servo path length), path
lengths taken through the turning points near each commanded reversal.

**Primary analysis.** OLS: `deficit ~ n_reversals + C(speed) + C(servo_id)`. Hypothesis: the
coefficient of `n_reversals` is positive. Report its estimate and 95% CI.

**Secondary analyses (pre-specified).**
1. **Kinematic check.** If the rotor stays still while the driver crosses the gap, every reversal
   costs one gap of load travel, so the slope should be (measured L2 free play) / 480°. Report the
   ratio of the estimated slope to this prediction, with a CI. A ratio below 1 means the load
   coasts across part of the gap; above 1 means extra compliance or servo lag.
2. **Vigor at fixed reversal count.** The speed effect within each K (`deficit ~ C(speed) + C(servo_id)`,
   per K). The kinematic model predicts none.
3. **Impact.** Median peak current in the 0.3 s after each reversal, by K and speed.

**Interpretation, fixed in advance.** A positive slope close to the kinematic prediction shows
that reversals degrade transmission fidelity *independently of motion vigor* at the transmission
level: a mechanism, not only a marker, for this coupling. It does not show that reversals cause
policy failure; the paper will say so. A slope near zero would contradict the transmission model
used in the simulation.

## Exploratory (not confirmatory)

- H3 repeated without nuts ("nuts0") to see whether load inertia changes the lost motion per reversal.
- H2, model identification: chirp profiles (`--profile chirp`) at each level, used to fit contact
  stiffness, damping and friction of the simulation's transmission model. Held-out validation
  profiles will be defined in a later, separately pushed protocol before that data is collected.

## Deviation log

| Date | Change | Reason |
|---|---|---|
| | | |
