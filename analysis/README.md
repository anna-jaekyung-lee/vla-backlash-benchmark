# Analysis pipeline

## v0.2

```bash
python analysis/v02_confirmatory.py data/v02 --fit R1 --test R3    # ~15 min, CPU
python analysis/plot_v02.py
```

`v02_confirmatory.py` was frozen before R3 was collected
([`../docs/v02-validation-and-freeze.md`](../docs/v02-validation-and-freeze.md)).
It runs `v02_prepare.py` (integrity checks, b = 0 removed, K = 200 risk set,
physics-step transmission statistics) and then the frozen
`held_out_model_ladder.py`, and applies the pre-registered decision rule. Its
output is in `results/v02_R3/`; with `--test R2` it gives the validation run
in `results/v02_R2/`. The bootstrap uses a fixed seed, so reruns are
identical.

## v0.3

| Script | Role |
|---|---|
| `v03_fit_monitor.py` | fits the per-task monitors on R1–R3 and writes `models/v03_monitor_<task>.json` (frozen for v0.3a) |
| `v03a_confirmatory.py <root>` | pre-registered v0.3a analysis of R4 ([`../docs/preregistration-v0.3a.md`](../docs/preregistration-v0.3a.md)) |
| `v03b_pilot_summary.py <root>` | exploratory summary of the v0.3b intervention pilot |
| `v03c_pilot_summary.py <root>` | exploratory summary of the v0.3c compensation pilot |
| `v03c_confirmatory.py <root>` | pre-registered v0.3c analysis of R5 ([`../docs/preregistration-v0.3c.md`](../docs/preregistration-v0.3c.md)); expects the `sim/` files frozen in commit `8b104a4` |
| `plot_v03c.py` | the v0.3c figure |
| `v04_nominal_summary.py <root>` | pi0.5 nominal check without backlash |
| `v04_pilot_summary.py <root>` | exploratory summary of the pi0.5 compensation pilot, with the plan's go/stop rules |
| `v04_confirmatory.py <root>` | pre-registered v0.4 analysis of R6 ([`../docs/preregistration-v0.4.md`](../docs/preregistration-v0.4.md)); expects the `sim/` files frozen in commit `6d15e1d` |
| `plot_v04.py` | the two-policy figure |
| `v05_pilot_summary.py <root>` | exploratory summary of the v0.5 sensing pilot, with the plan's go/stop rule |
| `v05_confirmatory.py <root>` | pre-registered v0.5 analysis of R7 and R8 ([`../docs/preregistration-v0.5.md`](../docs/preregistration-v0.5.md)); expects the `sim/` files frozen in commit `6965338` |
| `plot_v05.py` | the v0.5 figure |
| `v06_pilot_summary.py <root>` | exploratory summary of the v0.6 pilot (no link-side encoder), with the plan's go/stop rule |
| `v03_monitor_lib.py` | shared: model fitting, risk, tie-aware flagging |

Tests: `pytest analysis/tests`.

The rest of this page describes the v0.1.1 pipeline.

## One command

```bash
pip install -r ../requirements.txt
bash analysis/reproduce_all.sh             # from the repo root, ~15 min
```

This applies the `ee_path_length` correction (`data/raw/` → `data/corrected/`),
runs every analysis, and writes the raw script outputs plus a collected
`SUMMARY.md` to `results/corrected/` (not tracked in git).

On the v0.1.1 logs in `data/raw/` this reproduces the v0.1.1 numbers, which are
withdrawn: their b > 0 rows were produced by the timestep bug described in
[`../docs/erratum-2026-12.md`](../docs/erratum-2026-12.md). The pipeline itself is
unaffected and runs unchanged on new collections.

`AS_LOGGED=1 bash analysis/reproduce_all.sh` runs the same pipeline on the
CSVs exactly as logged (`results/as_logged/`).

Bootstrap CIs use a fixed seed, so reruns give identical numbers.

## The correction

Most CSVs store `ee_path_length` as a cumulative sum, logged by an outdated
copy of the wrapper; the feature is defined as a per-step mean.
`fix_ee_path_length.py` applies the exact conversion
`per_step = cumulative / (n_steps − 1)` (also for the 50/100/200-step
prefixes) and leaves files that already have per-step values unchanged. See
`docs/development-log.md`, item 13.

## Scripts

The six core scripts marked *frozen* are byte-for-byte the versions used for
the frozen confirmatory pipeline, which is why their comments and printed
output are in Korean. The correction, sweep summary, collector and driver
script were added at release.

| Paper | Script | Notes |
|---|---|---|
| Sec. 4 (Replicate 3 integrity check) | `replicate3_integrity_audit.py` | frozen |
| Sec. 5.2, Table 1, Fig. 2, App. C (step response, flat plateau) | `sweep_summary.py` | added at release |
| Sec. 5.3, Tables 2–3, Fig. 3 (confirmatory model ladder, bootstrap CIs, degraded-only check) | `held_out_model_ladder.py <fit.csv> <test.csv> <label>` | frozen |
| Sec. 5.4, Table 4 (cross-checkpoint transfer) | `held_out_model_ladder.py`, both directions | frozen |
| Sec. 5.5, Table 5 (leave-one-severity-out) | `leave_one_severity_out.py <csv> <label>` | frozen |
| Sec. 5.6, Fig. 4 (prefix windows) | `held_out_model_ladder.py` (prints all windows) | frozen |
| Sec. 6 (replanning-cadence mediation) | `causal_mediation.py <csv> <label>` | frozen |
| App. B (feature correction) | `fix_ee_path_length.py <in_dir> <out_dir>` | added at release |
| all | `collect_results.py <results_dir>` | added at release |

## Earlier stages (kept for the record)

Used during the exploratory phase and on the validation replicate. Several
were superseded after review exposed a flaw; the development log says which
and why. None produced a v0.1.1 number.

| Script | What it was for |
|---|---|
| `episode_regression.py` | first in-sample logistic regression of success on transmission state |
| `combined_model_analysis.py` | does backlash add anything once transmission state is in the model? |
| `flexible_baseline_analysis.py` | fairer severity baselines (indicator + log, categorical) |
| `multicollinearity_check.py` | correlation matrix, VIF, bootstrap coefficient stability |
| `task_interaction_test.py` | likelihood-ratio test for a task × state interaction |
| `held_out_prediction.py` | first held-out test (Replicate 1 → Replicate 2), three models |
| `plot_success_vs_state.py` | success against realized relative displacement |
| `prefix_k_analysis.py` | first prefix-window analysis (superseded by the windows in `held_out_model_ladder.py`) |
| `plateau_regression.py` | task-level plateau correlation with n = 3 tasks (not reported) |

Pseudo-R² values printed by the early scripts are McFadden's, which is not
variance explained.
