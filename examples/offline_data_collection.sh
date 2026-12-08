#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH=${CONFIG_PATH:-./examples/env_config.yaml}
BENCHMARK=${BENCHMARK:?Set BENCHMARK to 'alfworld' or 'webshop'}

if [[ "${BENCHMARK}" == "alfworld" ]]; then
    ENV_NAME="alfworld"
    ALGORITHM=${ALGORITHM:-beam_search}
    MAX_DEPTH=${MAX_DEPTH:-30}
    MAX_SIMULATIONS=${MAX_SIMULATIONS:-50}
    MODEL_NAME=${MODEL_NAME:-qwen2-5-1-5b-alfworld_sft}
elif [[ "${BENCHMARK}" == "webshop" ]]; then
    ENV_NAME="webshop"
    ALGORITHM=${ALGORITHM:-complete_mcts}
    MAX_DEPTH=${MAX_DEPTH:-15}
    MAX_SIMULATIONS=${MAX_SIMULATIONS:-50}
    MODEL_NAME=${MODEL_NAME:-Qwen2.5-1.5B-Chat}
else
    echo "BENCHMARK must be 'alfworld' or 'webshop'." >&2
    exit 1
fi

USE_FEWSHOT=${USE_FEWSHOT:-False}
MAX_CHILD=${MAX_CHILD:-4}
WORKERS=${WORKERS:-10}

BASE_URL=${MODEL_BASE_URL:-http://127.0.0.1:8000/v1}
API_KEY=${API_KEY:-empty}
TEMPERATURE=${TEMPERATURE:-1}
STOP_SEQUENCE=${STOP_SEQUENCE:-" <"}

DATA_SPLIT=${DATA_SPLIT:-train}
ENV_NUM=${ENV_NUM:-1000}
RESTART=${RESTART:-True}

NAME_SUFFIX=${NAME_SUFFIX:-test}

SAVE_DIR=${SAVE_DIR:-./datas}
mkdir -p "$SAVE_DIR"
# Generate timestamp if NAME_SUFFIX doesn't already contain one
if [[ "$NAME_SUFFIX" != *tasks_* ]]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    NAME_SUFFIX="${ENV_NUM}tasks_${TIMESTAMP}"
fi
SAVE_PATH=${SAVE_PATH:-"${SAVE_DIR}/${ENV_NAME}-${ALGORITHM}-${DATA_SPLIT}-${MODEL_NAME}-${NAME_SUFFIX}.jsonl"}

LOG_DIR=${LOG_DIR:-./run_logs}
mkdir -p "$LOG_DIR"
LOG_TS=$(date +%s)
LOG_PATH="${LOG_DIR}/runtime_log_${ENV_NAME}-${ALGORITHM}-${DATA_SPLIT}-${MODEL_NAME}-${NAME_SUFFIX}-${LOG_TS}.json"

python3 -m bgts.core_algos.build_tree_multiprocess \
        config=$CONFIG_PATH \
        method.env_name=$ENV_NAME \
        method.algorithm=$ALGORITHM \
        method.save_path="$SAVE_PATH" \
        method.log_path="$LOG_PATH" \
        algo.max_depth=$MAX_DEPTH \
        algo.max_simulations=$MAX_SIMULATIONS \
        algo.use_fewshot=$USE_FEWSHOT \
        algo.max_child=$MAX_CHILD \
        algo.workers=$WORKERS \
        model.base_url=$BASE_URL \
        model.api_key=$API_KEY \
        model.model_name=$MODEL_NAME \
        model.temperature=$TEMPERATURE \
        model.stop="$STOP_SEQUENCE" \
        env.data_split=$DATA_SPLIT \
        env.env_num=$ENV_NUM \
        env.restart=$RESTART \
        "$@"
