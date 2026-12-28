#!/bin/bash
# Prepare an Isaac-GR00T checkout for the v0.3b runs (docs/plan-v0.3.md).
#
#   cd <Isaac-GR00T checkout>
#   bash <vla-backlash-benchmark>/sim/scripts/setup_v03b.sh <vla-backlash-benchmark>
#
# - checks that the checkout's degradation_injection.py is the repo's (unchanged since v0.2);
# - copies monitor_intervention.py and compensation.py (v0.3c) next to it, and the frozen
#   monitors to v03_models/;
# - writes gr00t/eval/rollout_policy_v03.py: a copy of the already patched rollout_policy.py
#   with one import line changed, so that the v0.2 block builds the monitored wrapper when
#   LIBERO_MONITOR_JSON is set. rollout_policy.py itself is not modified.
set -euo pipefail
REPO=$(cd "${1:?path to the vla-backlash-benchmark checkout}" && pwd)
SRC=gr00t/eval/rollout_policy.py
DST=gr00t/eval/rollout_policy_v03.py
OLD='from degradation_injection import TransmissionEnvWrapper'
NEW='from monitor_intervention import transmission_wrapper_from_env as TransmissionEnvWrapper'

[ -f "$SRC" ] || { echo "run this from the Isaac-GR00T checkout ($SRC not found)"; exit 1; }
cmp -s "$REPO/sim/degradation_injection.py" degradation_injection.py \
  || { echo "degradation_injection.py here differs from $REPO/sim/degradation_injection.py"; exit 1; }
n=$(grep -c "^[[:space:]]*$OLD[[:space:]]*\$" "$SRC" || true)
[ "$n" = 1 ] || { echo "expected exactly one line '$OLD' in $SRC, found $n"; exit 1; }

cp "$REPO/sim/monitor_intervention.py" "$REPO/sim/compensation.py" .
mkdir -p v03_models
cp "$REPO"/models/v03_monitor_*.json v03_models/
sed "s/^\([[:space:]]*\)$OLD[[:space:]]*\$/\1$NEW/" "$SRC" > "$DST"

changed=$(diff "$SRC" "$DST" | grep -c '^[<>]' || true)
[ "$changed" = 2 ] || { echo "unexpected difference between $SRC and $DST ($changed changed lines)"; exit 1; }
grep -q "^[[:space:]]*$NEW\$" "$DST" || { echo "replacement line not found in $DST"; exit 1; }
diff "$SRC" "$DST" || true
echo
sha256sum degradation_injection.py monitor_intervention.py compensation.py "$SRC" "$DST" v03_models/*.json
echo "setup_v03b: OK"
