# Development log: what broke and how it was caught

Most of the time on this project went into finding out that a result was
wrong. This log keeps the problems that changed a number, a design decision,
or a piece of hardware, with how each was found. Dates are approximate.

## Simulation

**1. Action-space perturbation was physically meaningless (Jul 2026).**
The first wrapper added backlash-like hysteresis to the policy's Cartesian
end-effector command. Review pointed out this is hysteresis on arbitrary
Cartesian axes, not on any joint, so its severity has no counterpart on a
real arm. *Fix:* moved the model to joint torque. The old wrapper stays in the
code, unused (paper App. A).

**2. MuJoCo-level backlash breaks robosuite.**
A passive backlash joint in series with each motor joint is the textbook way
to model it in MuJoCo. robosuite collects every `<joint>` in the XML and
asserts the count equals the Panda's 7 DoF, so it fails immediately; equality
constraints don't help because the passive joint still needs a `<joint>` tag.
*Fix:* co-simulate the transmission in Python between the controller and the
actuators.

**3. Contact spring diverged at the control rate.**
Contact stiffness 5000 integrated at LIBERO's 20 Hz control step overflowed
within a few hundred steps. *Fix:* 25 internal substeps per control step;
MuJoCo's own timestep untouched.

**4. The adapter silently detached on every reset. A whole sweep was void.**
The first full severity sweep showed success ≈ 1.0 at every backlash value.
Comparing `id()` of the robot object before and after `env.reset()` showed
robosuite builds a new `Robot` on every reset, so the adapter attached at
construction disappeared after episode one, with no error. *Fix:*
`TransmissionEnvWrapper` re-attaches on every reset; a regression test pins
this. The sweep was discarded.

**5. The success label leaked the outcome.**
Early analyses used `n_steps < 720` as "success". Failed episodes run to the
limit, and `reversal_count` grows with episode length, so the predictor and
the label were partly the same quantity. *Fix:* capture the environment's
own `success` flag (`true_success`), and use `reversal_rate` (per step)
instead of the raw count.

**6. Unfair baseline.**
The first severity-only model used backlash as a single linear term, which
cannot represent the sharp drop from 0 to any nonzero backlash. *Fix:*
categorical and indicator-plus-log baselines (`flexible_baseline_analysis.py`);
the confirmatory `M_B` is categorical.

**7. `ee_path_length` encoded episode duration (Aug 12).**
Every generic feature was a mean or RMS except end-effector path length,
which was a cumulative sum, so it partly measured how long the episode ran.
*Fix:* per-step mean in the code, and the sweeps were re-collected
(`v4_fixed`). SCENE3's M_G pseudo-R² dropped from 0.925 to 0.625, which was
taken as confirmation. **It wasn't:** the re-collection ran with an outdated
copy of the wrapper on the cluster, so the fix never reached the data
(item 13). The drop compared two different collections, not two feature
definitions. The check should have looked at the feature itself (its scale,
and its correlation with episode length).

**8. Parallel envs corrupted a confirmatory CSV (Aug 13).**
With `n_envs > 1`, several wrapper processes checked "does the file exist?"
and wrote a header at the same time. In the Replicate 3 SCENE4 file a header
row landed mid-file and `true_success` parsed as strings
(`'True'`, `'true_success'`, `'False'`). Caught by the integrity audit before
any analysis. *Fix:* `fcntl.flock` around check-header-write; audited the
other 27 CSVs (only this one was affected); re-collected SCENE4 Replicate 3.
The corrupted file is kept in `data/superseded/`.

**9. Trajectory files overwrote each other.**
Each parallel env numbered its `.npz` files from 0, so 20 episodes produced
5 files. *Fix:* per-instance UUID in the filename (24 files as expected).

**10. A mathematical certainty was misread as a finding.**
In leave-one-severity-out, the severity-only model scored AUROC 0.500 ± 0, and
this was first reported as evidence that severity is uninformative. Within a fold every
episode has the same severity, so the model gives everyone the same score and
0.5 is guaranteed. *Fix:* evaluate the static baseline by pooled out-of-fold
log-loss and Brier score; reserve within-fold AUROC for realized-state models.

**11. The "test" set had been looked at.**
Replicate 2 was meant as the held-out test, but feature definitions changed
after seeing its results, which makes it a validation set. *Fix:* froze the
pipeline, collected Replicate 3, ran the audit, evaluated once. The paper's
headline numbers come only from Replicate 3 (re-run once after the item-13
correction, with no change to models or code).

**12. Reversal rate: marker, not mechanism.**
Varying the policy's replanning cadence changed reversal rate strongly, and
reversal rate predicted failure, but adjusting for generic motion vigor
removed its significance (p ≈ 0.11 in both tasks). Reported as a marker; the
hardware H3 experiment is designed to separate the two.

**13. The path-length fix had never reached the data (found at release, Nov 2026).**
Before publishing, every paper number was re-run from the files pulled off
the cluster. Most matched to the third decimal, but `ee_path_length` had a
median of about 1.5 in every file except one, with a +0.8 correlation with
episode length. As a per-step mean it should be about 0.005 m. The exception,
SCENE4 Replicate 3 v2, was re-collected after the item-8 fix and is the only
file logged with the current wrapper; it stores both the per-step value and
the cumulative one, and shows per-step = cumulative / (steps − 1) to 1e-16.
So the training sets and two of the three test sets held the leaky cumulative
feature, and in SCENE4 the model had been fit on cumulative values and tested
on per-step values 300× smaller.
*Fix:* apply the exact conversion to every affected file
(`analysis/fix_ee_path_length.py`) and re-run the unchanged pipeline once.
The primary result got stronger (M_all − M_B up in every task). The draft's
claim that the informative signal family is task-dependent did not survive:
it rested on SCENE4, where the scale mismatch had crippled the generic model
(AUROC 0.639 → 0.931 after correction).
The same check found that the draft's cross-checkpoint table reproduced
exactly only from the superseded `v3_generic` file, the leave-one-severity-out
table matched no released file, and the sweep table came from an earlier
sweep whose per-episode data were not kept. All three were recomputed from
Replicate 1. The nominal success range in the draft (92–100%) was also
wrong; the data said 85–91%. *(Both withdrawn, item 23.)*
Lessons: log the version of the logging code into every row; check a fixed
feature's values, not just a downstream metric; and keep one script that
regenerates every reported number, then actually run it before publishing.

**14. Extra rows in a finished data file (found at release).**
The SCENE4 mediation result came out as p = 0.0003 instead of 0.106. The
file had 48 nominal episodes (b = 0, `n_action_steps` = 16) appended after
the 204 intervention episodes, most likely by a later run whose logging
environment variables still pointed at that file. With the intervention rows
only, p = 0.106 exactly. *Fix:* split the appended rows into
`data/exploratory/` (losslessly; concatenation restores the original).
Lesson: give every run its own output file, and audit row counts per
condition for every file, not just the confirmatory ones.

**15. "Non-monotonic plateau" was noise.**
The draft described success across nonzero backlash levels as a
non-monotonic, task-specific plateau. Tested properly (chi-square across
levels and a logistic slope on log b, in each of nine collections), success
shows no detectable dependence on b once b > 0. The response is a step. This
is also why the severity-only model is at chance among degraded episodes.
*Withdrawn (item 22):* the step was produced by the timestep bug.

**16. Robocasa was a dead end for now.**
The wrapper attaches to all 396 Robocasa tasks without changes, but no public
GR00T checkpoint ships a Robocasa action head, so there was no policy to test.

**22. The motor model ran 25× faster than real time. All b > 0 results void (Dec 2026).**
The adapter integrated the 0.05 s control period on every call, but robosuite
calls `robot.control()` on every 0.002 s physics step, 25 times per
`env.step()`. The fix for item 3 had assumed one call per control step. The
unit tests called the adapter directly with dt = 0.002 s and so never saw
robosuite's call path. Found in a code review that traced that path and
noticed that joint-velocity RMS in the public logs jumps at b > 0 and then
stays flat across a 100× range of b, which is the item-15 "step". *Fix:*
integrate one physics step per call; log the integrated time per `env.step()`
in every row; tests that drive the adapter through robosuite's loop and
through real robosuite. v0.1.1's b > 0 results were withdrawn
([`erratum-2026-12.md`](erratum-2026-12.md)).

**23. A leftover wrapper degraded every episode, b = 0 included (Dec 2026).**
The cluster's GR00T `rollout_policy.py` still had a line from the July–August
action-space wear experiments in `create_eval_env()`, which builds every
evaluation environment. It wrapped every environment in `DegradationInjectionWrapper`
with `k_wear = 0.3`, so each episode gained action-space backlash that grew
with use: a median of 1.6° by the end of the episode, and 13.5° at the 90th
percentile. The wrapper's own log ran until 14 August, past the last v0.1.1
data file (13 August). Found while setting up the corrected collection, by
diffing the cluster's `rollout_policy.py` against upstream. All v0.1.1
simulation results, including the b = 0 baseline, were withdrawn. *Fix:*
removed the line; the collection script now refuses to start if
`create_eval_env()` contains the wrapper, and records the hash of both
`degradation_injection.py` and `rollout_policy.py`. Lesson: verify the code
that actually ran, not the code in the repository.

**24. The intervention assumed array actions (v0.3b pilot, Dec 2026).**
`MonitoredTransmissionEnvWrapper` changed the action passed to `env.step()`, assuming a flat
OSC array. In GR00T's LIBERO env that action is a dict, so all 12 pilot jobs stopped at the
first step of their self-check, before any data were written. The self-check had been set up for
exactly this: every episode treated from step 20, so that a problem with the intervention fails
fast. *Fix:* the intervention now acts on the 7-dimensional command the robot's controller
receives, after the env has converted the policy's action; the env-facing action passes through
untouched. Tests cover dict actions, the 25 physics substeps per control step, and real robosuite.

**25. Neither intervention rescued flagged episodes (v0.3b pilot, Dec 2026).**
Slowing the arm (`scale` 0.5) or low-pass filtering its commands (`smooth` 0.7) after a flag at
step 200 did not raise success on flagged episodes in any task, and lowered it on unflagged
episodes in five of six cells. By the rule written in the plan before the pilot, no confirmatory
run followed. The monitor itself worked online. Lesson: an outside change to a closed-loop
policy's commands is something the policy then reacts to; a remedy is more likely to work below
the policy (v0.3c, compensation in the transmission) than between the policy and the robot.

**26. A compensator that underestimated b trapped the motor in the gap (v0.3c, Dec 2026).**
Told 0.7 b, the compensator pulled the motor to a point inside the gap and held it there, so the
joint transmitted no torque and the end-effector path error rose from 16–34 mm to 118–150 mm.
Found on a scripted robosuite motion before the confirmatory run. *Fix:* the compensator switches
off once the motor passes the assumed flank. With the true b the output is unchanged bit for bit,
so the pilot stayed valid. Tests now cover wrong estimates in both directions.

**27. Compensation below the policy worked where changing its commands did not (v0.3c, Dec 2026).**
On R5 it raised success under large backlash in all three tasks, SCENE3 included, where the
monitor had not worked. The gain shrinks a lot when b is wrong by 30%, so on hardware the limit is
likely to be how well b can be identified. All 48 jobs finished without reruns.

**28. pi0.5 runs through the same environment and backlash model (v0.4, Dec 2026).**
openpi's LIBERO example builds its own environment; we kept Isaac-GR00T's instead, so that only the
policy changes, and wrote a client for it. Two problems were found before any data: websockets 15
drops the connection while the openpi server compiles its first inference (pinned 14.2, plus a
warm-up request), and a renderer error printed at worker exit, which was checked to lose no
episodes. Without backlash, pi0.5 reached 0.904 over the ten LIBERO-10 tasks (openpi reports 0.924
with fixed initial states).

**29. The compensator transferred to pi0.5 without retuning (v0.4, Dec 2026).**
Gains set on a scripted motion for GR00T worked for pi0.5 in all three tasks on R6. What differed was
the size of the loss: pi0.5 holds up better in SCENE4 and LIVING_ROOM2, so it had less to recover,
and it was less hurt by a wrong backlash estimate. All 48 jobs finished without reruns.

**30. With noisy sensors, the v0.3c law turned noise into torque (v0.5, Dec 2026).**
Given encoder resolution, noise and latency, v0.3c's damping term acted on a differenced, noisy gap
and added end-effector path error even at b = 1e-4 on the scripted motion. A law that damps on the
fine motor encoder, filters the coarse link encoder heavily, and stays off within the sensors'
resolution of the flanks removed that. In the pilot it kept the full gain for both policies. On the
scripted motion it still adds error at b = 0.05–0.1, which the pilot did not test; R7 and R8 do.

**31. A motor-side compensator that made things worse, four times (v0.6, Dec 2026).**
Without a link encoder the gap is estimated from the motor's encoder and current. On the scripted
motion the first versions were worse than no compensation. A load observer read the motor's own
acceleration as load (an Euler position update and a motor model 10-20% off), so it saw contacts
that were not there; its velocity lagged too much for the damping term; a fixed push to finish a
crossing hammered the flank; and the link keeps moving while the motor crosses. An oracle run with
the true gap and contact matched v0.3c, which separated the law from the estimates. Each fix is in
[`plan-v0.6.md`](plan-v0.6.md); the version kept stops 20% short of the estimated flank.

## Hardware

**17. Wrong horn series.** Bought HNX430-N102 (XL430/XC430). The XL330 needs
HNX330-N102; horns don't cross series.

**18. 12 V on 6 V servos.** All three XL330s reported 11.9–12.0 V with
hardware-error bit 0 (input voltage). Caught by reading the status registers
before driving anything; moved to a 5 V supply. `dxl_read_status.py` now
flags voltage outside 3.7–6.0 V.

**19. "0 servos found" at every baud rate.** One connector in the daisy chain
was not fully seated, which hides every servo behind it.

**20. "There is no status packet!" on an ID change that worked.** The servo
switches ID mid-transaction; re-scanning showed the new IDs. The script now
says to re-scan instead of reporting failure.

**21. Misread a part's role.** FPX330-H101 is the hinge frame that rotates
with the horn, not a body mount. An intermediate design put the backlash in
drilled FPX330 frames; reading the ROBOTIS drawing (hole circle ⌀12) ruled out
an earlier arc-slot plate. Final design: one printed rotor with four notch
widths.
