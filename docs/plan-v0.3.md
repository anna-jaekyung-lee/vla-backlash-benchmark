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

## v0.3c: backlash compensation in the controller

Classic remedy, no monitor: when the commanded torque on a joint reverses, add a feed-forward
pulse that closes the gap quickly, using the calibrated backlash b. It acts inside the
transmission, below the policy, so the policy sees an arm that does what it is told: the
opposite of the v0.3b interventions, which changed the policy's commands. Question: does the drop in
success move to larger b (it starts near 0.05 rad now)? Not coded yet. It will be designed after
the v0.3b pilot, with its own pilot and pre-registration, and with unit tests on the adapter.

## Hardware (in parallel)

H1, characterizing the real servos' backlash on the printed rig, continues independently. Its
measured b range tells us which simulated levels are realistic for an XL330-class actuator.

## Order and time

| Step | Needs | Cluster time |
|---|---|---|
| v0.3a pre-registration push | this commit | none |
| R4 collection + analysis | v0.2 cluster files | about 1 day |
| v0.3b pilot | v0.3 patch block on the cluster | about 1 day |
| v0.3b pre-registration + R5 | pilot result | 1–2 days |
| v0.3c | design after pilot | later |
