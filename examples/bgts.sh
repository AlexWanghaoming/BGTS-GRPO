#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: bash examples/bgts.sh {sample|train|eval} {alfworld|webshop} RUN_NAME" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
BENCHMARK=$2
[[ $3 =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid run name" >&2; exit 2; }
RUN_ID="$BENCHMARK-$3"
TREE_DATA_PATH="datas/$RUN_ID.jsonl"
ALGO=beam_search
case "$BENCHMARK" in
  alfworld) MODEL_NAME=qwen2-5-1-5b-alfworld_sft ;;
  webshop) MODEL_NAME=qwen2-5-1-5b-webshop-sft ;;
  *) echo "Unknown benchmark: $BENCHMARK" >&2; exit 2 ;;
esac
case "$1" in
  sample)
    [[ ! -e "$TREE_DATA_PATH" ]] || { echo "Tree file exists. Choose a new run name." >&2; exit 1; }
    TASK_ARGS=()
    ENV_NUM=1000
    if [[ "$BENCHMARK" == webshop ]]; then
      ENV_NUM=10
      TASK_ARGS=('env.env_paths=[fixed_3,fixed_4,fixed_5,fixed_6,fixed_7,fixed_8,fixed_9,fixed_10,fixed_11,fixed_12]')
    fi

    BENCHMARK="$BENCHMARK" ALGORITHM="$ALGO" MODEL_NAME="$MODEL_NAME" \
      DATA_SPLIT=train ENV_NUM="$ENV_NUM" MAX_DEPTH=30 MAX_SIMULATIONS=50 \
      MAX_CHILD=4 SAVE_PATH="$TREE_DATA_PATH" \
      bash examples/offline_data_collection.sh "${TASK_ARGS[@]}"
    ;;
  train)
    MODEL_PATH="downloads/huggingface/models/BGTS/$MODEL_NAME"
    GPU_IDS=${GPU_IDS:-0,1}
    export RAY_ADDRESS=local

    BENCHMARK="$BENCHMARK" ALGO="$ALGO" MODEL_PATH="$MODEL_PATH" \
      TREE_DATA_PATH="$TREE_DATA_PATH" ENV_CONFIG_PATH=examples/env_config.yaml \
      OUTPUT_NAME="$RUN_ID" GPU_IDS="$GPU_IDS" bash examples/offline_train.sh
    ;;
  eval)
    if [[ -n ${STEP:-} ]]; then
      ACTOR_DIR="saves/$RUN_ID/global_step_$STEP/actor"
    else
      ACTOR_DIR=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["last_actor_path"])' "saves/$RUN_ID/checkpoint_tracker.json")
    fi
    checkpoint=$(basename "$(dirname "$ACTOR_DIR")")
    STEP=${checkpoint#global_step_}
    python3 scripts/model_merger.py --local_dir "$ACTOR_DIR"

    EVAL_NUM=-1
    if [[ "$BENCHMARK" == webshop ]]; then EVAL_NUM=3; fi
    ENV_NUM="$EVAL_NUM" MODEL_PATH="$ACTOR_DIR/huggingface" GPU_IDS="${GPU_IDS:-0}" \
      DATA_ROOT="dataset/eval-$RUN_ID" OUTPUT_NAME="$RUN_ID-eval-step-$STEP" \
      BENCHMARK="$BENCHMARK" bash examples/eval.sh
    ;;
  *) echo "Unknown stage: $1" >&2; exit 2 ;;
esac
