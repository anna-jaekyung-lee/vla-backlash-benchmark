# v0.4 plan: does the compensation result hold for another policy?

28 December 2026.

v0.3c showed that closing the backlash gap below the policy recovers much of GR00T N1.7's lost
success. The compensator does not know which policy is running, so it should help others too.
v0.4 tests that with pi0.5, using openpi's public `pi05_libero` checkpoint.

**What stays the same.** Simulator, tasks, reset procedure, success check, step limit (720),
backlash model, compensator and its gains. The gains are not retuned for pi0.5.

**What differs.** The policy, and how it is run, which follows openpi's LIBERO example: 5 executed
actions per chunk (GR00T: 8) and 10 idle steps after each reset while objects settle. The client
is [`sim/pi05_integration/rollout_pi05.py`](../sim/pi05_integration/rollout_pi05.py). Each worker
runs a fixed number of episodes.

## Step 1: nominal check

All ten LIBERO-10 tasks, transmission model bypassed (b = 0), 50 episodes each, base seed
202612284. openpi reports 92.4% on LIBERO-10, with the benchmark's fixed initial states and 520
steps after the 10 idle ones; our resets are random, so an exact match is not expected.

Rule, written before the run: go on if success within 530 steps is at least 0.87 over the ten
tasks and at least 0.70 on each of the three tasks used so far. Otherwise look for an integration
error first.

**Result (28 December 2026): go on.** Mean success within 530 steps 0.904 over the ten tasks; 0.90,
0.98 and 0.94 on SCENE3, SCENE4 and LIVING_ROOM2
([`results/v04_pi05_nominal/summary.md`](../results/v04_pi05_nominal/summary.md)). The low task is
KITCHEN_SCENE8 (two moka pots) at 0.44; it is not used below.

## Step 2: pilot

The three v0.3 tasks, compensation off and on (told the true b), b = 1e-4, 0.1, 0.2, 0.3, 0.5, 100
episodes per job. It checks that backlash lowers pi0.5's success at all, and gives the effect size
for planning. 30 jobs, base seed 202612285. Read with `python analysis/v04_pilot_summary.py <root>`.

Rules, written before the pilot:

- *Is there a loss to recover?* A task counts only if, without compensation, success pooled over
  b >= 0.2 is significantly below success at b = 1e-4. If fewer than two tasks count, pi0.5 is robust
  to this backlash; that is the result, and there is no confirmatory run on this grid.
- *Go on* to the confirmatory run if compensation raises success pooled over b >= 0.2 (CI lower bound
  above 0) in at least two tasks, and at b = 1e-4, pooled over tasks, the drop is not significant.

**Result (28 December 2026): go on.** 30 jobs, 3,000 episodes
([`results/v04_pi05_pilot/summary.md`](../results/v04_pi05_pilot/summary.md)). Without compensation,
backlash lowered success pooled over b >= 0.2 in all three tasks, though less than for GR00T outside
SCENE3. Compensation raised it in all three; at b = 1e-4 it changed nothing.

| Task | Loss without compensation (b >= 0.2 vs 1e-4) | Gain from compensation (b >= 0.2) |
|---|---|---|
| SCENE3 | −0.490 [−0.548, −0.415] | +0.357 [+0.284, +0.424] |
| SCENE4 | −0.123 [−0.175, −0.054] | +0.127 [+0.080, +0.175] |
| LIVING_ROOM2 | −0.077 [−0.121, −0.014] | +0.063 [+0.021, +0.107] |

## Step 3: confirmatory run

Pre-registered in [`preregistration-v0.4.md`](preregistration-v0.4.md): replicate R6, the v0.3c
design and tests unchanged.

**Result (29 December 2026): supported in all three tasks, and the safety test passed.** 48 jobs,
10,800 episodes, no reruns ([`results/v04_R6/summary.md`](../results/v04_R6/summary.md)). Pooled over
b = 0.2, 0.3, 0.5: +0.342 [+0.291, +0.390], +0.162 [+0.128, +0.196] and +0.068 [+0.040, +0.098] in
SCENE3, SCENE4 and LIVING_ROOM2, smallest in LIVING_ROOM2 as expected. At b = 1e-4: −0.008
[−0.020, +0.003] against a margin of −0.05. Told the wrong b (±30%), the compensator still beat no
compensation in every task.

## Later

The seven other LIBERO-10 tasks for the monitor (does one work on a task it was not fit on?), and a
comparison with published failure detectors.
