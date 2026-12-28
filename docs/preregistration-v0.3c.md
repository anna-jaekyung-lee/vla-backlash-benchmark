# Pre-registration: v0.3c backlash compensation

28 December 2026. Committed before any R5 data exist. Background and pilot:
[`plan-v0.3.md`](plan-v0.3.md#v03c-backlash-compensation-in-the-transmission).

## Hypotheses

- **Primary.** Closing the gap with an added motor torque raises task success under large backlash.
- **Safety.** At near-zero backlash (b = 1e-4) compensation lowers success by less than 5
  percentage points.

The pilot (exploratory, 3,117 episodes) gave pooled gains over b ≥ 0.2 of +0.23, +0.33 and
+0.12 in SCENE3, SCENE4 and LIVING_ROOM2. At b = 1e-4 the differences were −0.04, −0.02 and
+0.02, each with a CI that includes 0. The pilot rule said compensation must "not lower"
success there without saying how that would be judged. We read it as "no significant drop" and
proceeded; the safety test below replaces it with a stated margin. We expect the primary
hypothesis to hold in all three tasks.

## Data: R5

Same tasks, checkpoint, step limit and `n_envs` = 5 as v0.2. Base seed 202612283. 48 jobs.

| Arm | Compensator | Levels b (rad) |
|---|---|---|
| `none` | off | 1e-4, 0.1, 0.2, 0.3, 0.5 |
| `gap_pd` | told the true b | 1e-4, 0.1, 0.2, 0.3, 0.5 |
| `gap_pd_lo` | told 0.7 b | 0.2, 0.3, 0.5 |
| `gap_pd_hi` | told 1.3 b | 0.2, 0.3, 0.5 |

200 episodes requested per job, 400 at b = 1e-4. With 1,200 episodes per arm, the safety test
has about 99% power if compensation costs nothing and about 90% if it costs 1.3 points, the
pilot's average. All delivered episodes are analyzed; none are excluded by outcome or length.

A job that crashes or fails an integrity check is deleted and rerun with the same seed, and the
rerun is logged. The analysis refuses to report any outcome unless all 48 files are present and
complete, with the frozen code hashes, seed, settings and one freeze commit.

## Tests

1. **Primary**, per task: success(`gap_pd`) − success(`none`), pooled over b = 0.2, 0.3, 0.5.
   Supported for a task if the 95% CI's lower bound is above 0; supported overall if that holds
   in at least 2 of 3 tasks.
2. **Safety**, b = 1e-4 pooled over the three tasks: the same difference. Non-inferior if the
   95% CI's lower bound is above −0.05.

CIs are Newcombe hybrid score intervals. The two are reported separately. "Compensation helps at
no meaningful cost" is claimed only if both pass.

**Secondary, no decision rule:** each level separately, b = 0.1 included; `gap_pd_lo` and
`gap_pd_hi` against `none`, pooled over b = 0.2, 0.3, 0.5.

## Change to the compensator since the pilot

Before R5, the wrong-b arms were tried on the scripted robosuite motion (no policy, no task
outcome). A compensator told 0.7 b held the motor inside the gap, and the path error rose to
118–150 mm. It now switches off once the motor passes the assumed flank. With the true b that
condition never applies: the output was bit-for-bit that of the pilot code on random torque
sequences. Mean path error after the change (3 seeds):

| b | off | told 0.7 b | told b | told 1.3 b |
|---|---|---|---|---|
| 0.2 | 16.3 mm | 25.6 | 9.1 | 17.3 |
| 0.3 | 22.8 mm | 17.1 | 11.5 | 25.7 |
| 0.5 | 33.7 mm | 19.9 | 16.8 | 55.8 |

So a wrong b, and overestimating it in particular, may remove the benefit or do harm.

## Limits known in advance

The compensator reads motor and link positions without noise or delay. Results apply to that
idealized case, one policy and three tasks. Episodes are treated as independent.

## Frozen files

R5 is analyzed once, with `python analysis/v03c_confirmatory.py <root>`. The script was tested
on a stand-in resampled from the pilot.

| File | SHA-256 |
|---|---|
| `analysis/v03c_confirmatory.py` | `061c545ec5834c4aa7849309b13219e845710a4c158b80aeb0e2574cf0032ab9` |
| `analysis/v03c_pilot_summary.py` | `2efeef4124b58f2a5627194c903dec989d5133a0d40ce00262807ee258840564` |
| `analysis/v02_prepare.py` | `b7131645172c73122332f069ef8df10c1ef59e7ce25e7b08166ecf8bad1271e7` |
| `sim/degradation_injection.py` | `ced97f2b3f443699e54a55f3ec3bd0057a2587b072b0fcbde5eb54795f53b756` |
| `sim/monitor_intervention.py` | `0d8868a54e071311e43d753e85f1a10e976b1a6056680fdbe47b2bdb85f97bec` |
| `sim/compensation.py` | `295dadfcc17c6b7051134a6f46f3fd49eee12e9f95929c7c9a71937aecbf0374` |

Deviations are logged in [`development-log.md`](development-log.md) with the date and reason.
