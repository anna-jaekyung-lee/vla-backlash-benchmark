#!/bin/bash
# Prepare an Isaac-GR00T checkout for the v0.6 runs (docs/plan-v0.6.md), after setup_v03b.sh,
# setup_v05.sh and, for pi0.5, setup_pi05.sh.
#
#   cd <Isaac-GR00T checkout>
#   bash <vla-backlash-benchmark>/sim/scripts/setup_v06.sh <vla-backlash-benchmark>
#
# Copies compensation_motor.py and rollout_pi05_v06.py, and writes gr00t/eval/rollout_policy_v06.py:
# rollout_policy.py with the one import line changed so that the v0.2 block builds its wrapper
# through compensation_motor.transmission_wrapper_from_env. Earlier files are not modified.
set -euo pipefail
REPO=$(cd "${1:?path to the vla-backlash-benchmark checkout}" && pwd)
SRC=gr00t/eval/rollout_policy.py
DST=gr00t/eval/rollout_policy_v06.py
OLD='from degradation_injection import TransmissionEnvWrapper'
NEW='from compensation_motor import transmission_wrapper_from_env as TransmissionEnvWrapper'

[ -f "$SRC" ] || { echo "run this from the Isaac-GR00T checkout ($SRC not found)"; exit 1; }
for f in degradation_injection.py monitor_intervention.py compensation.py compensation_sensing.py; do
  cmp -s "$REPO/sim/$f" "$f" || { echo "$f here differs from the repo; run setup_v03b.sh and setup_v05.sh first"; exit 1; }
done
n=$(grep -c "^[[:space:]]*$OLD[[:space:]]*\$" "$SRC" || true)
[ "$n" = 1 ] || { echo "expected exactly one line '$OLD' in $SRC, found $n"; exit 1; }

cp "$REPO/sim/compensation_motor.py" .
cp "$REPO/sim/pi05_integration/rollout_pi05_v06.py" .
[ -f rollout_pi05.py ] && cmp -s "$REPO/sim/pi05_integration/rollout_pi05.py" rollout_pi05.py \
  || echo "note: rollout_pi05.py missing or different here; pi0.5 jobs need setup_pi05.sh"
sed "s/^\([[:space:]]*\)$OLD[[:space:]]*\$/\1$NEW/" "$SRC" > "$DST"
changed=$(diff "$SRC" "$DST" | grep -c '^[<>]' || true)
[ "$changed" = 2 ] || { echo "unexpected difference between $SRC and $DST ($changed changed lines)"; exit 1; }
diff "$SRC" "$DST" || true
echo
sha256sum degradation_injection.py monitor_intervention.py compensation.py compensation_sensing.py \
  compensation_motor.py rollout_pi05_v06.py "$SRC" "$DST"
echo "setup_v06: OK"
