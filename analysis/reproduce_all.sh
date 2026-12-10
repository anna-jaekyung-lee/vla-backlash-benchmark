#!/usr/bin/env bash
# Re-run every analysis behind the paper from data/raw/ and write the outputs to results/.
#
#   bash analysis/reproduce_all.sh             # paper numbers: ee_path_length corrected first
#   AS_LOGGED=1 bash analysis/reproduce_all.sh # same pipeline on the CSVs exactly as logged
#                                              # (reproduces the pre-correction draft numbers)
#
# Takes ~15 minutes on a laptop (bootstrap resampling dominates). Requires requirements.txt.
# The analysis scripts themselves are unmodified from the versions used for the draft.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
A=analysis

if [[ "${AS_LOGGED:-0}" == "1" ]]; then
  D=data/raw; OUT=results/as_logged
else
  D=data/corrected; OUT=results/corrected
  echo "== correcting ee_path_length -> $D"
  python $A/fix_ee_path_length.py data/raw "$D"
fi
mkdir -p "$OUT"
run() { local out="$1"; shift; echo "== $out"; python "$@" > "$OUT/$out.txt" 2>&1; }

run integrity_audit   $A/replicate3_integrity_audit.py $D/libero_diag_scene3_replicate3_FINAL.csv \
                        $D/libero_diag_scene4_replicate3_FINAL_v2.csv $D/libero_diag_livingroom2_replicate3_FINAL.csv
run sweep_summary     $A/sweep_summary.py \
                        $D/libero_diag_scene3_v4_fixed.csv SCENE3_R1 $D/libero_diag_scene3_replicate2.csv SCENE3_R2 \
                        $D/libero_diag_scene3_spatial_crosspolicy.csv SCENE3_spatial \
                        $D/libero_diag_scene4_v4_fixed.csv SCENE4_R1 $D/libero_diag_scene4_replicate2.csv SCENE4_R2 \
                        $D/libero_diag_scene_livingroom2_v3.csv LIVING_ROOM_R1 \
                        $D/libero_diag_scene3_replicate3_FINAL.csv SCENE3_R3 $D/libero_diag_scene4_replicate3_FINAL_v2.csv SCENE4_R3 \
                        $D/libero_diag_livingroom2_replicate3_FINAL.csv LIVING_ROOM_R3
# confirmatory: fit Replicate 1, evaluate once on Replicate 3 (full episode + prefix windows)
run ladder_SCENE3      $A/held_out_model_ladder.py $D/libero_diag_scene3_v4_fixed.csv $D/libero_diag_scene3_replicate3_FINAL.csv SCENE3
run ladder_SCENE4      $A/held_out_model_ladder.py $D/libero_diag_scene4_v4_fixed.csv $D/libero_diag_scene4_replicate3_FINAL_v2.csv SCENE4
run ladder_LIVING_ROOM $A/held_out_model_ladder.py $D/libero_diag_scene_livingroom2_v3.csv $D/libero_diag_livingroom2_replicate3_FINAL.csv LIVING_ROOM
# cross-checkpoint transfer (SCENE3, both directions)
run xcheck_L10_to_SPATIAL $A/held_out_model_ladder.py $D/libero_diag_scene3_v4_fixed.csv $D/libero_diag_scene3_spatial_crosspolicy.csv L10_to_SPATIAL
run xcheck_SPATIAL_to_L10 $A/held_out_model_ladder.py $D/libero_diag_scene3_spatial_crosspolicy.csv $D/libero_diag_scene3_v4_fixed.csv SPATIAL_to_L10
# leave-one-severity-out on the 8-level Replicate 1 grids
run loso_SCENE3        $A/leave_one_severity_out.py $D/libero_diag_scene3_v4_fixed.csv SCENE3
run loso_SCENE4        $A/leave_one_severity_out.py $D/libero_diag_scene4_v4_fixed.csv SCENE4
run loso_LIVING_ROOM   $A/leave_one_severity_out.py $D/libero_diag_scene_livingroom2_v3.csv LIVING_ROOM
# replanning-cadence mediation (does not use ee_path_length)
run mediation_SCENE3   $A/causal_mediation.py $D/libero_diag_actionsteps_scene3_v2.csv SCENE3
run mediation_SCENE4   $A/causal_mediation.py $D/libero_diag_actionsteps_scene4_v2.csv SCENE4

python $A/collect_results.py "$OUT" > "$OUT/SUMMARY.md"
echo "done -> $OUT/SUMMARY.md"
