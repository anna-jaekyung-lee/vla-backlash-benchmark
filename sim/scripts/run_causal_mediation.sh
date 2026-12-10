#!/usr/bin/env bash
# Replanning-cadence intervention (paper Sec. "Causal Status of the Reversal-Rate Marker").
# Fixed backlash, vary n_action_steps; n_action_steps is copied into each CSV row.
#
# Usage: POLICY_HOST=... POLICY_PORT=... bash sim/scripts/run_causal_mediation.sh <task> <out_csv> [n_episodes]
set -euo pipefail
TASK="${1:?libero task name}"; OUT_CSV="${2:?output csv}"; N_EPISODES="${3:-30}"
REPO_SIM="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_SIM:${PYTHONPATH:-}"
export LIBERO_JOINT_TRANSMISSION=1 LIBERO_BACKLASH_RAD=0.01 LIBERO_DIAGNOSTIC_LOG="$OUT_CSV"
for nas in 1 2 4 8 12 16; do
  echo "=== n_action_steps=$nas (backlash fixed at 0.01 rad) ==="
  LIBERO_EXTRA_LOG_N_ACTION_STEPS="$nas" python gr00t/eval/rollout_policy.py \
    --n_episodes "$N_EPISODES" \
    --policy_client_host "${POLICY_HOST:-127.0.0.1}" --policy_client_port "${POLICY_PORT:-5678}" \
    --max_episode_steps "${MAX_EPISODE_STEPS:-720}" \
    --env_name "libero_sim/$TASK" --n_action_steps "$nas" --n_envs "${N_ENVS:-5}"
done
