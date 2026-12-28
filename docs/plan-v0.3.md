# v0.3 plan: from diagnosis to a remedy

28 December 2026.

v0.2 showed that the first 200 steps of an episode say more about whether it will fail than
the imposed backlash does. That result is a diagnosis. v0.3 asks whether it can be used: first
as a monitor that flags failing episodes (v0.3a), then as a trigger for an intervention that
rescues them (v0.3b). v0.3c tests a controller-side remedy that does not need a monitor.

## v0.3a: confirm the monitor on new data

Pre-registered in [`preregistration-v0.3a.md`](preregistration-v0.3a.md). No new simulation
code.

1. Commit and push the pre-registration with the frozen monitors (`models/`).
2. Collect R4 with the v0.2 collection script, `REP=R4`, base seed 202612234, and the
   pre-registration commit as `FREEZE_COMMIT`. The cluster copies of `degradation_injection.py`
   and `rollout_policy.py` stay as they were for v0.2.
3. Run `python analysis/v03a_confirmatory.py <root>` once and publish the output with the R4
   data.

Cluster time: 24 jobs of about 5–15 minutes, the same as one v0.2 replicate.

## v0.3b: does acting on the monitor help?

Detection is not rescue: some failures may already be irreversible at step 200 (an object
dropped, a drawer jammed). v0.3b measures what an intervention does after the monitor decides.

**Design.** `sim/monitor_intervention.py` runs a frozen monitor inside the rollout. By default
it is M_G, which uses only motion statistics that any robot logs; `LIBERO_MONITOR_MODEL=M_GS`
selects the monitor that also uses transmission statistics (see the addendum to the v0.3a
pre-registration for why the two are kept apart). At step 200 it computes the episode's risk and flags it if the risk is above the frozen threshold.
Separately, and without looking at the flag, it assigns the episode to treatment with
probability 0.5. Treated episodes get the intervention for the rest of the episode. Because
treatment is randomized inside both the flagged and the unflagged group, one collection gives:

- the effect of the intervention on flagged episodes (the ones it is meant for);
- its effect on unflagged episodes (the cost of a false alarm);
- from those, the success of intervening on flagged episodes only, never, or at random at the
  same rate.

Every row logs the online risk, and the analysis re-scores it from the logged prefix columns.
The two must agree; this is checked in the tests (fake env and real robosuite) and in every
analysis run.

**Interventions**, applied to the arm part of the command the robot's controller receives
(after the environment has converted the policy's action; the gripper is untouched):

| Name | What it does | Rationale |
|---|---|---|
| `scale` | multiplies the arm action by a factor, e.g. 0.5 | slower motion, smaller overshoot when the gap closes |
| `smooth` | low-pass filters the arm action, e.g. factor 0.7 | fewer direction reversals at action-chunk boundaries |

**Step 1, pilot (exploratory).** All three tasks, b = 0.2 and 0.3, `scale` 0.5 and
`smooth` 0.7, 100 episodes per job: 12 jobs. Base seed 202612281, monitor M_G. Each job's
self-check first runs two episodes with every episode treated from step 20, so that a problem
with the intervention shows up before the main run. Read with
`python analysis/v03b_pilot_summary.py <root>`. Pick the intervention with the largest effect on
flagged episodes that does not lower success on unflagged ones. If neither helps flagged
episodes, record that, and go to v0.3c without a v0.3b confirmatory run.

**Pilot result (28 December 2026): neither intervention helped.** 12 jobs, 1,247 episodes, all
self-checks passed, and the online risk equalled the offline re-scoring in every file
([`results/v03b_pilot/summary.md`](../results/v03b_pilot/summary.md), data in
[`data/v03b_pilot/`](../data/v03b_pilot/)). Effect of the intervention on flagged episodes
(treated − untreated success, b = 0.2 and 0.3 pooled, 95% CI):

| Task | `scale` 0.5 | `smooth` 0.7 |
|---|---|---|
| SCENE3 | −0.08 [−0.30, +0.16] | −0.34 [−0.53, −0.08] |
| SCENE4 | +0.15 [−0.05, +0.35] | −0.04 [−0.21, +0.17] |
| LIVING_ROOM2 | −0.10 [−0.31, +0.12] | −0.07 [−0.29, +0.15] |

On unflagged episodes the interventions lowered success in five of six cells, significantly for
both in SCENE3 (−0.21 and −0.28). The only positive estimate, `scale` in SCENE4, has a CI that
includes 0 and lowers success on unflagged episodes (−0.11 [−0.22, +0.00]). By the rule above,
neither intervention goes on to a confirmatory run; choosing the one positive cell out of six
would be selection after the fact.

What the pilot does show (exploratory):

- The monitor works online. Among untreated episodes, flagged ones failed at 0.62–0.85 and
  unflagged ones at 0.06–0.16 in SCENE4 and LIVING_ROOM2 (SCENE3: 0.42–0.58 against 0.26–0.34).
- Slowing down costs time. 83–97% of failures ran to the 720-step limit, and `scale` lengthened
  successful episodes (median 290 → 356 steps in LIVING_ROOM2, 330 → 428 in SCENE3).
- Smoothing hurts without lengthening episodes. A likely reason is that GR00T acts in closed
  loop: when the arm stops doing what it was told, the policy's next actions react to that.
  Changing the policy's commands from outside works against the policy.

**Step 2, confirmatory (pre-registered after the pilot).** Not run: see the pilot result above.
Kept for reference: New replicate R5, the chosen
intervention, b = 0.15, 0.2, 0.3 and 0.5, 200 episodes per level. Primary: among flagged
episodes, success when treated minus success when untreated, CI lower bound above 0 in at least
2 of 3 tasks. Secondary: the three policy values above.

**Cluster changes, after R4 (done).** From the Isaac-GR00T checkout, run
[`sim/scripts/setup_v03b.sh`](../sim/scripts/setup_v03b.sh) with the path to a checkout of this
repository. It copies `monitor_intervention.py` and the frozen monitors, and writes
`gr00t/eval/rollout_policy_v03.py`: a copy of the patched `rollout_policy.py` with one import
line changed, so that the v0.2 block builds the monitored wrapper. `rollout_policy.py` and
`degradation_injection.py` stay as they were for v0.2 and R4. (Pasting
[`rollout_policy_patch_v03.py`](../sim/gr00t_integration/rollout_policy_patch_v03.py) into an
unpatched checkout does the same.) Per job, set:

```
LIBERO_MONITOR_JSON=<repo>/models/v03_monitor_<task>.json
LIBERO_MONITOR_MODEL=M_G             # default; M_GS adds transmission statistics
LIBERO_INTERVENTION=scale            # or smooth
LIBERO_INTERVENTION_PARAM=0.5        # 0.7 for smooth
LIBERO_TREAT_PROB=0.5
LIBERO_TREAT_SEED=<job seed>
```

## Scope: why three tasks, and SCENE3

v0.3a's monitor worked in SCENE4 and LIVING_ROOM2 and not in SCENE3, as predicted. v0.3b keeps
the same three tasks, because each task needs its own frozen monitor, which needs fitting data
from that task, and changing tasks would mix two questions. Two follow-ups are planned after
v0.3b, as v0.4:

- **More tasks.** The other seven LIBERO-10 tasks, to ask how often the monitor works, and
  whether a monitor fit on some tasks works on a task it has never seen (leave-one-task-out).
  With three tasks, "two of three" says little about tasks in general.
- **Why not SCENE3.** Exploratory: whether SCENE3's failures are decided later than step 200,
  or by events that motion statistics do not capture. This needs later prefix windows in the
  logs, which the v0.2 wrapper does not write (it logs 50, 100 and 200 steps).

## v0.3c: backlash compensation in the transmission

The v0.3b interventions changed the policy's commands and the policy reacted badly. v0.3c acts
on the motor, inside the transmission, so that the arm does what the policy asked.

**Compensator** ([`sim/compensation.py`](../sim/compensation.py), `gap_pd`). While a joint is in
the gap and its commanded torque is above 1 Nm, add a motor torque that drives the motor to the
flank on the side of the commanded torque: a spring-damper on the motor–link displacement
(K = 1000 Nm/rad, D = 60 Nm·s/rad, at most 50 Nm). In contact it adds nothing. It needs encoders
on both sides of the gear and the backlash width, so it is the better-informed case; a
motor-encoder-only version that estimates the displacement would come next if this one helps.
`degradation_injection.py` is unchanged: the compensated adapter is a subclass, and with the
compensation off it matches the v0.2 adapter bit for bit (tested).

**Gains, chosen without the policy or task outcomes.** On a scripted robosuite motion
([`sim/scripts/check_compensation.py`](../sim/scripts/check_compensation.py), 5 seeds), mean
end-effector path error against the unmodified robot:

| b | 1e-4 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| off | 9.5 mm | 11.7 | 11.1 | 15.8 | 23.9 | 37.8 |
| compensated (default gains) | 9.5 mm | 11.3 | 9.4 | 10.2 | 12.8 | 18.7 |

Higher gains overshoot into the flank and make the path worse (K = 2·10⁴ without a deadband:
35.9 mm at b = 0.3); without the 1 Nm deadband the compensator chatters between flanks on joints
whose commanded torque hovers around zero.

**Pilot (exploratory).** All three tasks, b = 1e-4, 0.1, 0.2, 0.3 and 0.5, compensation `none`
and `gap_pd` (`none` runs the v0.2 physics through the same code path), 100 episodes per job:
30 jobs, base seed 202612282. Read with `python analysis/v03c_pilot_summary.py <root>`.

**Rule, written before the pilot.** If compensation raises success pooled over b ≥ 0.2 in at
least 2 of 3 tasks, and does not lower it at b = 1e-4, it goes on to a pre-registered
confirmatory run on a new replicate (b = 0.1, 0.2, 0.3, 0.5; 200 episodes per level; primary:
pooled success difference over b ≥ 0.2, CI lower bound above 0 in at least 2 of 3 tasks).
Otherwise the result is recorded and v0.3 closes with the monitor (v0.3a) as its main result.

**Pilot result (28 December 2026): compensation helped in all three tasks.** 30 jobs, 3,117
episodes ([`results/v03c_pilot/summary.md`](../results/v03c_pilot/summary.md)). Success pooled
over b ≥ 0.2, without → with compensation:

| Task | Off | Compensated | Difference [95% CI] |
|---|---|---|---|
| SCENE3 | 0.57 | 0.80 | +0.23 [+0.16, +0.30] |
| SCENE4 | 0.56 | 0.88 | +0.33 [+0.26, +0.39] |
| LIVING_ROOM2 | 0.62 | 0.74 | +0.12 [+0.05, +0.19] |

At b = 1e-4 no task changed significantly (−0.04, −0.02, +0.02). The confirmatory run is
pre-registered in [`preregistration-v0.3c.md`](preregistration-v0.3c.md).

**Confirmatory result (28 December 2026): supported in all three tasks, and the safety test
passed.** R5, 48 jobs, 10,989 episodes, no reruns
([`results/v03c_R5/summary.md`](../results/v03c_R5/summary.md)). Pooled over b = 0.2, 0.3, 0.5:
+0.225 [+0.175, +0.275], +0.349 [+0.302, +0.394] and +0.194 [+0.143, +0.243] in SCENE3, SCENE4 and
LIVING_ROOM2. At b = 1e-4: −0.011 [−0.030, +0.008] against a margin of −0.05. A compensator told
the wrong b (±30%) kept a smaller part of the gain. Next for this line: a compensator that has to
estimate b and the displacement, and the hardware rig.

## Hardware (in parallel)

H1, characterizing the real servos' backlash on the printed rig, continues independently. Its
measured b range tells us which simulated levels are realistic for an XL330-class actuator.

## Order and time

| Step | Needs | Cluster time |
|---|---|---|
| v0.3a pre-registration push | | done |
| R4 collection + analysis | v0.2 cluster files | done |
| v0.3b pilot | v0.3 setup on the cluster | done |
| v0.3b pilot record | pilot result | done |
| v0.3c pilot | compensation on the cluster | done |
| v0.3c R5 collection + analysis | pre-registration push | done |
