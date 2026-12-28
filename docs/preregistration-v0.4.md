# Pre-registration: v0.4 backlash compensation with pi0.5

28 December 2026. Committed before any R6 data exist. Plan and earlier steps:
[`plan-v0.4.md`](plan-v0.4.md).

## Question

v0.3c showed, for GR00T N1.7, that closing the backlash gap below the policy recovers much of the
success lost to backlash ([`preregistration-v0.3c.md`](preregistration-v0.3c.md),
[`results/v03c_R5/summary.md`](../results/v03c_R5/summary.md)). The compensator does not know which
policy is running. v0.4 asks whether the result holds for a second policy, pi0.5 (openpi's
`pi05_libero` checkpoint, commit `215abfb`), with the compensator and its gains unchanged.

## Hypotheses and tests

The same as v0.3c, applied to pi0.5:

1. **Primary**, per task: success(`gap_pd`) − success(`none`), pooled over b = 0.2, 0.3, 0.5.
   Supported for a task if the 95% CI's lower bound is above 0; supported overall if that holds in
   at least 2 of 3 tasks.
2. **Safety**, b = 1e-4 pooled over the three tasks: the same difference. Non-inferior if the 95%
   CI's lower bound is above −0.05.

CIs are Newcombe hybrid score intervals. The two are reported separately; "compensation helps
pi0.5 at no meaningful cost" is claimed only if both pass.

**Secondary, no decision rule:** each level separately, b = 0.1 included; `gap_pd_lo` and
`gap_pd_hi` (compensator told 0.7 b and 1.3 b) against `none`, pooled over b = 0.2, 0.3, 0.5. A
side-by-side comparison with GR00T's R5 is descriptive only: the two policies run with different
chunk lengths (5 and 8 executed actions) and pi0.5 has 10 idle steps after each reset.

## What the pilot showed (exploratory, 3,000 episodes)

[`results/v04_pi05_pilot/summary.md`](../results/v04_pi05_pilot/summary.md). Without compensation,
pi0.5 is more robust than GR00T in SCENE4 and LIVING_ROOM2 (success pooled over b ≥ 0.2: 0.84 and
0.89, against 0.96–0.97 at b = 1e-4) and about as sensitive in SCENE3 (0.49 against 0.98).
Compensation raised pooled success by +0.357 [+0.284, +0.424], +0.127 [+0.080, +0.175] and
+0.063 [+0.021, +0.107] in SCENE3, SCENE4 and LIVING_ROOM2; at b = 1e-4, pooled, +0.007
[−0.021, +0.035].

We expect the primary hypothesis to hold in all three tasks, with the smallest effect in
LIVING_ROOM2, and the safety test to pass. If the pilot rates are right, the power for the
LIVING_ROOM2 primary test is about 0.99, and above 0.99 for the others and for the safety test.

## Data: R6

pi0.5, same tasks, simulator, environment code, step limit (720), backlash model and compensator
gains as v0.3c; client [`sim/pi05_integration/rollout_pi05.py`](../sim/pi05_integration/rollout_pi05.py),
unchanged since the nominal check and the pilot. Base seed 202612286. 48 jobs:

| Arm | Compensator | Levels b (rad) |
|---|---|---|
| `none` | off | 1e-4, 0.1, 0.2, 0.3, 0.5 |
| `gap_pd` | told the true b | 1e-4, 0.1, 0.2, 0.3, 0.5 |
| `gap_pd_lo` | told 0.7 b | 0.2, 0.3, 0.5 |
| `gap_pd_hi` | told 1.3 b | 0.2, 0.3, 0.5 |

200 episodes per job, 400 at b = 1e-4. All delivered episodes are analyzed; none are excluded by
outcome or length. A job that crashes or fails an integrity check is deleted and rerun with the
same seed, and the rerun is logged. The analysis refuses to report any outcome unless all 48 files
are present and complete, with the frozen code hashes, policy, openpi commit, seed, settings and
one freeze commit.

## Limits known in advance

Idealized compensator (motor and link positions without noise or delay, b known except in the
wrong-b arms), simulation only, two policies, three tasks. Episodes are treated as independent.

## Frozen files

R6 is analyzed once, with `python analysis/v04_confirmatory.py <root>`. It reuses the v0.3c
analysis functions unchanged. It was tested on a stand-in resampled from the pilot.

| File | SHA-256 |
|---|---|
| `analysis/v04_confirmatory.py` | `8ff21a122e35f4da0781ac17732d96b3c156004bb3b938640146705908eceebd` |
| `analysis/v03c_confirmatory.py` | `061c545ec5834c4aa7849309b13219e845710a4c158b80aeb0e2574cf0032ab9` |
| `analysis/v03c_pilot_summary.py` | `2efeef4124b58f2a5627194c903dec989d5133a0d40ce00262807ee258840564` |
| `analysis/v02_prepare.py` | `b7131645172c73122332f069ef8df10c1ef59e7ce25e7b08166ecf8bad1271e7` |
| `sim/degradation_injection.py` | `ced97f2b3f443699e54a55f3ec3bd0057a2587b072b0fcbde5eb54795f53b756` |
| `sim/monitor_intervention.py` | `0d8868a54e071311e43d753e85f1a10e976b1a6056680fdbe47b2bdb85f97bec` |
| `sim/compensation.py` | `295dadfcc17c6b7051134a6f46f3fd49eee12e9f95929c7c9a71937aecbf0374` |
| `sim/pi05_integration/rollout_pi05.py` | `7dd2102422a6469f316f28bcdde529d029ae1b77b7e515661874bef4a3a1fc34` |

Deviations are logged in [`development-log.md`](development-log.md) with the date and reason.
