# Pre-registration: v0.5 compensation with realistic sensing

29 December 2026. Committed before any R7 or R8 data exist. Plan, sensing presets, control law and
pilot: [`plan-v0.5.md`](plan-v0.5.md).

## Question

The compensator confirmed in v0.3c (GR00T, R5) and v0.4 (pi0.5, R6) read the simulation's motor and
link states exactly. Does it still help when it reads them through realistic sensors: encoders with
finite resolution and noise, 1 ms of latency, a 1 kHz control loop and velocities estimated by
differencing (the `good` preset, control law `robust`, [`sim/compensation_sensing.py`](../sim/compensation_sensing.py))?

## Hypotheses and tests, for each policy separately

1. **Primary**, per task: success(`good`) − success(`none`), pooled over b = 0.3 and 0.5. Supported
   for a task if the 95% CI's lower bound is above 0; supported for the policy if that holds in at
   least 2 of 3 tasks.
2. **Safety**, b = 1e-4 pooled over the three tasks: the same difference. Non-inferior if the 95% CI's
   lower bound is above −0.05.

CIs are Newcombe hybrid score intervals. The two policies are reported separately, with no
correction for testing two. "Compensation with realistic sensing helps at no meaningful cost" is
claimed for a policy only if both of its tests pass.

**Secondary, no decision rule:**
- Each arm (`exact`, `good`, `poor`) against `none`, by task and level, and pooled over tasks.
- **b = 0.1.** Not in the pilot. On the scripted motion, realistic sensing added path error at
  b = 0.05–0.1 (a lot with `poor`), so it may cost success there. We will report it as found.
- `good` against `exact` pooled over b = 0.3 and 0.5: what realistic sensing costs.

## What the pilot showed (exploratory, 7,344 episodes)

[`results/v05_pilot/summary.md`](../results/v05_pilot/summary.md). Pooled over b = 0.3 and 0.5,
`good` raised success over `none` by +0.29, +0.28 and +0.41 (GR00T: LIVING_ROOM2, SCENE3, SCENE4) and
+0.10, +0.41 and +0.21 (pi0.5), with every CI above 0, and kept 0.89–1.28 of the gain of `exact`.
`poor` kept most of it too. At b = 1e-4, pooled: −0.016 [−0.059, +0.026] (GR00T) and −0.007
[−0.029, +0.015] (pi0.5).

We expect the primary hypothesis to hold in all three tasks for both policies, and the safety test
to pass for both. The smallest effect is likely pi0.5 in LIVING_ROOM2; at the pilot's rates the
power there is above 0.99.

## Data: R7 (GR00T N1.7) and R8 (pi0.5)

Same tasks, simulator, environment code, step limit (720), backlash model, gains and clients as the
pilot. Base seeds 202612293 (R7) and 202612294 (R8). For each policy, 4 arms × 4 levels × 3 tasks =
48 jobs:

| Arm | Compensator |
|---|---|
| `none` | off |
| `exact` | v0.3c, exact sensing |
| `good` | `robust` law, `good` sensing |
| `poor` | `robust` law, `poor` sensing |

Levels b = 1e-4, 0.1, 0.3 and 0.5 rad. 200 episodes per job, 400 at b = 1e-4. All delivered episodes
are analyzed; none are excluded by outcome or length. A job that crashes or fails an integrity check
is deleted and rerun with the same seed, and the rerun is logged. The analysis refuses to report any
outcome unless all 96 files are present and complete, with the frozen code hashes, seed, settings,
policy and one freeze commit.

## Limits known in advance

Sensors are modeled, not measured: the presets are assumptions about hardware. b is known to the
compensator. Simulation only, two policies, three tasks. Episodes are treated as independent.

## Frozen files

R7 and R8 are analyzed once, together, with `python analysis/v05_confirmatory.py <root>`. It was
tested on a stand-in resampled from the pilot.

| File | SHA-256 |
|---|---|
| `analysis/v05_confirmatory.py` | `fb9cfedd27a6b73f5d11adb512ab446ce8044b8130e5aab4dedaea142f49fe1d` |
| `analysis/v03c_confirmatory.py` | `061c545ec5834c4aa7849309b13219e845710a4c158b80aeb0e2574cf0032ab9` |
| `analysis/v03c_pilot_summary.py` | `2efeef4124b58f2a5627194c903dec989d5133a0d40ce00262807ee258840564` |
| `analysis/v02_prepare.py` | `b7131645172c73122332f069ef8df10c1ef59e7ce25e7b08166ecf8bad1271e7` |
| `sim/degradation_injection.py` | `ced97f2b3f443699e54a55f3ec3bd0057a2587b072b0fcbde5eb54795f53b756` |
| `sim/monitor_intervention.py` | `0d8868a54e071311e43d753e85f1a10e976b1a6056680fdbe47b2bdb85f97bec` |
| `sim/compensation.py` | `295dadfcc17c6b7051134a6f46f3fd49eee12e9f95929c7c9a71937aecbf0374` |
| `sim/compensation_sensing.py` | `a728e5840e201f879076a0c83e874b8ef3eeded90925c921c99d4f3859f94723` |
| `sim/pi05_integration/rollout_pi05.py` | `7dd2102422a6469f316f28bcdde529d029ae1b77b7e515661874bef4a3a1fc34` |
| `sim/pi05_integration/rollout_pi05_v05.py` | `3d9c1fe965e980b1284489a1ec0a144b78b4532c095d21eee9c18c9bffc10e55` |

Deviations are logged in [`development-log.md`](development-log.md) with the date and reason.
