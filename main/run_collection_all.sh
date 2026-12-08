#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
COLLECTION_SCRIPT="${ROOT_DIR}/examples/offline_data_collection.sh"

export ALFWORLD_API_URL=${ALFWORLD_API_URL:-http://127.0.0.1:36001}
export MODEL_BASE_URL=${MODEL_BASE_URL:-http://127.0.0.1:8000/v1}
export MODEL_NAME=${MODEL_NAME:-qwen2-5-1-5b-alfworld_sft}
export MAX_DEPTH=${MAX_DEPTH:-30}
export MAX_SIMULATIONS=${MAX_SIMULATIONS:-50}
export MAX_CHILD=${MAX_CHILD:-4}
export WORKERS=${WORKERS:-10}
export ENV_NUM=${ENV_NUM:-1000}

DEFAULT_ALGORITHMS=(
    mcts
    complete_mcts
    beam_search
    two_level_beam
    best_first_tree_search
    self_eval_beam
    coat
    mc_nest
)

if (( $# > 0 )); then
    algorithms=("$@")
elif [[ -n "${ALGORITHMS:-}" ]]; then
    read -r -a algorithms <<< "$ALGORITHMS"
else
    algorithms=("${DEFAULT_ALGORITHMS[@]}")
fi

for algorithm in "${algorithms[@]}"; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting ALGORITHM=${algorithm}"
    BENCHMARK=alfworld ALGORITHM="$algorithm" bash "$COLLECTION_SCRIPT"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished ALGORITHM=${algorithm}"
done