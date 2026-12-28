#!/bin/bash
# Prepare pi0.5 (openpi) next to an Isaac-GR00T checkout already set up by sim/scripts/setup_v03b.sh.
#
#   cd <Isaac-GR00T checkout>
#   bash <vla-backlash-benchmark>/sim/pi05_integration/setup_pi05.sh <vla-backlash-benchmark> <new dir for pi0.5>
#
# Installs openpi (pinned commit) with its own Python environment, downloads the pi05_libero
# checkpoint and the tokenizer, and installs a websocket client into a separate directory. The
# Isaac-GR00T checkout and its environments are not modified, apart from one new file:
# rollout_pi05.py. Safe to rerun.
set -euo pipefail
REPO=$(cd "${1:?path to the vla-backlash-benchmark checkout}" && pwd)
mkdir -p "${2:?directory for openpi, checkpoint and client}"
DEST=$(cd "$2" && pwd)
COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
LIBERO_PY="$PWD/gr00t/eval/sim/LIBERO/libero_uv/.venv/bin/python"

[ -x "$LIBERO_PY" ] || { echo "run this from the Isaac-GR00T checkout ($LIBERO_PY not found)"; exit 1; }
for f in degradation_injection.py monitor_intervention.py compensation.py; do
  cmp -s "$REPO/sim/$f" "$f" || { echo "$f here differs from the repo; run sim/scripts/setup_v03b.sh first"; exit 1; }
done
free_gb=$(df -Pk "$DEST" | awk 'NR==2 {print int($4/1048576)}')
[ "$free_gb" -ge 50 ] || { echo "only ${free_gb} GB free in $DEST, need 50"; exit 1; }

[ -d "$DEST/openpi/.git" ] || git clone -q https://github.com/Physical-Intelligence/openpi "$DEST/openpi"
git -C "$DEST/openpi" fetch -q origin "$COMMIT" || true
git -C "$DEST/openpi" checkout -q "$COMMIT"
(cd "$DEST/openpi" && env -u VIRTUAL_ENV GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen)

export OPENPI_DATA_HOME="$DEST/cache"
(cd "$DEST/openpi" && JAX_PLATFORMS=cpu .venv/bin/python - <<'PY'
from openpi.shared import download
print(download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"}))
print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero", gs={"token": "anon"}))
PY
)

# websockets 15's client drops the connection while the server compiles its first inference
uv pip install -q --python "$LIBERO_PY" --target "$DEST/client" --no-deps --upgrade websockets==14.2
cp "$REPO/sim/pi05_integration/rollout_pi05.py" .
PYTHONPATH="$DEST/client:$DEST/openpi/packages/openpi-client/src" "$LIBERO_PY" -c "
import websockets
from openpi_client import image_tools, websocket_client_policy
assert websockets.__version__ == '14.2', websockets.__version__
print('client imports OK')"
du -sh "$DEST/cache" | cut -f1
sha256sum rollout_pi05.py
echo "setup_pi05: OK"
