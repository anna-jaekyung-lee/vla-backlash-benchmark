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

## Step 2: pilot

The three v0.3 tasks, compensation off and on (told the true b), b = 1e-4, 0.1, 0.2, 0.3, 0.5, 100
episodes per job. It checks that backlash lowers pi0.5's success at all, and gives the effect size
for planning.

## Step 3: confirmatory run

Pre-registered after the pilot, on a new replicate, with the v0.3c primary and safety tests.

## Later

The seven other LIBERO-10 tasks for the monitor (does one work on a task it was not fit on?), and a
comparison with published failure detectors.
