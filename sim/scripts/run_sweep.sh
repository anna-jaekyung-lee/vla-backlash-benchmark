#!/usr/bin/env bash
# Backlash severity sweep for one LIBERO task against a running GR00T policy server.
#
# Usage:
#   POLICY_HOST=<server-host> POLICY_PORT=5678 \
#   bash sim/scripts/run_sweep.sh <libero_task_name> <out_csv> [n_episodes] [n_envs]
#
# Run from the Isaac-GR00T repo root with the LIBERO venv active and
# rollout_policy.py patched (see sim/gr00t_integration/). Start the server first:
#   uv run python gr00t/eval/run_gr00t_server.py \
#       --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
#       --embodiment-tag LIBERO_PANDA --use-sim-policy-wrapper --port 5678
#
# Severity grids used in the paper:
#   exploratory : 0 0.01 0.02 0.05 0.1 0.2 0.5 1.0
#   confirmatory: 0 0.01 0.1 1.0
set -euo pipefail

TASK="${1:?libero task name, e.g. KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it}"
OUT_CSV="${2:?output diagnostics csv}"
N_EPISODES="${3:-50}"
N_ENVS="${4:-5}"
POLICY_HOST="${POLICY_HOST:-127.0.0.1}"
POLICY_PORT="${POLICY_PORT:-5678}"
BACKLASH_GRID="${BACKLASH_GRID:-0 0.01 0.1 1.0}"
N_ACTION_STEPS="${N_ACTION_STEPS:-8}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-720}"

REPO_SIM="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_SIM:${PYTHONPATH:-}"
# Refuse to run if anything besides the transmission block wraps the environments
# (v0.1.1: a leftover wear wrapper in create_eval_env() invalidated all data; see
# docs/erratum-2026-12.md). Run from the Isaac-GR00T root.
if sed -n '/^def create_eval_env/,/^def /p' gr00t/eval/rollout_policy.py | grep -q "Wrapper(env, WearModel\|DegradationInjectionWrapper"; then
  echo "ABORT: create_eval_env() in gr00t/eval/rollout_policy.py still applies DegradationInjectionWrapper" >&2
  exit 1
fi
sha256sum gr00t/eval/rollout_policy.py "$(python -c 'import degradation_injection as d; print(d.__file__)')" \
  > "${OUT_CSV%.csv}_code.sha256"
export LIBERO_JOINT_TRANSMISSION=1
export LIBERO_DIAGNOSTIC_LOG="$OUT_CSV"

for b in $BACKLASH_GRID; do
  echo "=== $TASK  backlash=$b rad  n=$N_EPISODES ==="
  LIBERO_BACKLASH_RAD="$b" python gr00t/eval/rollout_policy.py \
    --n_episodes "$N_EPISODES" \
    --policy_client_host "$POLICY_HOST" \
    --policy_client_port "$POLICY_PORT" \
    --max_episode_steps "$MAX_EPISODE_STEPS" \
    --env_name "libero_sim/$TASK" \
    --n_action_steps "$N_ACTION_STEPS" \
    --n_envs "$N_ENVS"
done
echo "done -> $OUT_CSV"
