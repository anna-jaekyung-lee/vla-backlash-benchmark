# v0.2: validation on R2 and freeze before R3

22 December 2026. This follows [`preregistration-v0.2.md`](preregistration-v0.2.md)
(commit `7fb61eb`). The commit that adds this file is the freeze commit. R3 is
collected only after it is pushed.

## R1 and R2 collection

- 48 jobs: 2 replicates × 3 tasks × 8 conditions. Base seeds 202612231 (R1)
  and 202612232 (R2), 100 episodes requested, `n_envs` = 5.
- 104 episodes were delivered per condition, except R2 LIVING_ROOM2 at b = 0
  with 103. b = 0 is not part of the model ladder.
- Every job ran with `degradation_injection.py` sha256 `ced97f2b3f44…` and the
  cluster `rollout_policy.py` sha256 `10249d325218…`, the version with the
  leftover wrapper removed ([`erratum-2026-12.md`](erratum-2026-12.md)).
- All 48 files passed the integrity checks in `analysis/v02_prepare.py`.
  Their SHA-256 hashes are in [`data/v02/R1R2_sha256.txt`](../data/v02/R1R2_sha256.txt).
- One job was rerun: R2 LIVING_ROOM2 at b = 0.05. Its policy server could not
  bind its network port because another process on the node was already using
  it. No episode ran and no data were written. The job was cancelled and rerun
  with the same seed. The collection script now asks the OS for a free port at
  start-up instead of deriving one from the job ID.

## Validation: fit on R1, evaluate on R2

Output of `python analysis/v02_confirmatory.py <root> --fit R1 --test R2`.
K = 200 risk set: 710–714 episodes per task and replicate.

| Task | AUROC M_B | AUROC M_all | ΔAUROC (M_all − M_B) | 95% CI |
|---|---|---|---|---|
| SCENE3 | 0.719 | 0.768 | +0.049 | [+0.023, +0.076] |
| SCENE4 | 0.815 | 0.888 | +0.073 | [+0.042, +0.106] |
| LIVING_ROOM2 | 0.781 | 0.894 | +0.114 | [+0.074, +0.154] |

| Task | M_S − M_B | M_all − M_BG |
|---|---|---|
| SCENE3 | −0.002 [−0.013, +0.008] | −0.000 [−0.009, +0.008] |
| SCENE4 | −0.001 [−0.012, +0.011] | −0.000 [−0.006, +0.005] |
| LIVING_ROOM2 | +0.088 [+0.051, +0.125] | +0.004 [−0.014, +0.022] |

The full summary, with the success rates by b, is reproduced by the command
above.

## Changes after looking at R2

None. The features, model specification, preprocessing, window, bootstrap and
decision rule are as pre-registered.

One pattern was seen on R2 and not acted on. At K = 200, M_all's gain over
M_B comes from the generic motion features. The transmission-state features
add nothing once backlash and generic motion are in the model (M_all − M_BG),
and on their own they beat M_B only in LIVING_ROOM2. These are secondary
comparisons. They are reported for R3 as registered.

## Freeze

This commit adds `analysis/v02_confirmatory.py`, which runs the registered
analysis end to end: it builds the analysis files with `v02_prepare.py`, runs
`held_out_model_ladder.py`, reads the primary statistic (the `M_all - M_B`
line of the `[prefix-200]` block on the K = 200 files) and applies the
decision rule. It adds no statistics of its own beyond the registered
secondary success-by-b summaries. `v02_prepare.py` and
`held_out_model_ladder.py` are unchanged since `7fb61eb`. The runner was
tested by running it on R1 → R2, which gave the numbers above.

| File | SHA-256 |
|---|---|
| `analysis/v02_prepare.py` | `b7131645172c73122332f069ef8df10c1ef59e7ce25e7b08166ecf8bad1271e7` |
| `analysis/held_out_model_ladder.py` | `cd64736adc95303c0da2ed6084b5c192bc1ee1e2c193c536ac61b76f291c5ef9` |
| `analysis/v02_confirmatory.py` | `5cd365640cf509441965df787f668ff115517a2c93caa4a96a5a1ee1a5affd17` |

R3 uses base seed 202612233. Each R3 job records the freeze commit's hash. R3
is analyzed once, with:

```
python analysis/v02_confirmatory.py <root> --fit R1 --test R3
```
