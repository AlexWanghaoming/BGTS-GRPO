#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$(pwd)}
BENCHMARK=${BENCHMARK:?"Set BENCHMARK=alfworld or BENCHMARK=webshop"}
MODEL_PATH=${MODEL_PATH:?"Set MODEL_PATH to the model checkpoint (HuggingFace format)"}

# ---- Parameters ----
ENV_CONFIG_PATH=${ENV_CONFIG_PATH:-"${PROJECT_ROOT}/examples/env_config.yaml"}
TRAIN_CONFIG_PATH=${TRAIN_CONFIG_PATH:-"${PROJECT_ROOT}/examples/config.yaml"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"${PROJECT_ROOT}/saves"}
DATA_ROOT=${DATA_ROOT:-"${PROJECT_ROOT}/dataset"}
GPU_IDS=${GPU_IDS:-0}
N_GPUS=$(echo "$GPU_IDS" | awk -F',' '{print NF}')
ENV_NUM=${ENV_NUM:--1}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-8}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-2048}
TEMPERATURE=${TEMPERATURE:-0.0}
ALGO_TAG=${ALGO_TAG:-unknown}

# ---- Setup ----
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TRAIN_MODEL=$(basename "$MODEL_PATH")
OUTPUT_NAME=${OUTPUT_NAME:-"${BENCHMARK}-${ALGO_TAG}-${TRAIN_MODEL}-eval-${TIMESTAMP}"}
EVAL_DATA_PATH="${DATA_ROOT}/${BENCHMARK}/test_eval.parquet"
RESULTS_DIR="${OUTPUT_ROOT}/${OUTPUT_NAME}/results"
LOG_FILE="${OUTPUT_ROOT}/${OUTPUT_NAME}/eval.log"
mkdir -p "${RESULTS_DIR}" "${DATA_ROOT}/${BENCHMARK}"

echo "========================================"
echo "BGTS Evaluation"
echo "========================================"
echo "Benchmark:  ${BENCHMARK}"
echo "Model:      ${MODEL_PATH}"
echo "Output:     ${OUTPUT_ROOT}/${OUTPUT_NAME}"
echo "GPUs:       ${GPU_IDS} (${N_GPUS})"
echo "========================================"

# Step 1: Create test dataset if missing
if [ ! -f "${EVAL_DATA_PATH}" ]; then
    echo "[DATA] Creating test dataset..."
    CREATE_ARGS=(--benchmark "${BENCHMARK}" --output "${EVAL_DATA_PATH}")
    if [ "${ENV_NUM}" -gt 0 ]; then
        CREATE_ARGS+=(--env-num "${ENV_NUM}")
    fi
    python3 "${PROJECT_ROOT}/scripts/create_test_dataset.py" "${CREATE_ARGS[@]}"
fi

# Step 2: Prepare env config (set results_path and env_name)
TMP_ENV_CONFIG=$(mktemp --suffix=.yaml -t "bgts_eval_${BENCHMARK}_XXXXXX")
trap 'rm -f "${TMP_ENV_CONFIG}"' EXIT
python3 -c "
import yaml
with open('${ENV_CONFIG_PATH}') as f: cfg = yaml.safe_load(f)
cfg['method']['env_name'] = '${BENCHMARK}'
cfg['method']['save_path'] = ''
cfg['method']['log_path'] = ''
cfg['method']['results_path'] = '${RESULTS_DIR}'
cfg['env']['data_split'] = 'test'
cfg['env']['restart'] = False
if int('${ENV_NUM}') > 0: cfg['env']['env_num'] = int('${ENV_NUM}')
with open('${TMP_ENV_CONFIG}', 'w') as f: yaml.dump(cfg, f, default_flow_style=False)
"

# Step 3: Run evaluation
echo "[EVAL] Running... log: ${LOG_FILE}"
CUDA_VISIBLE_DEVICES="${GPU_IDS}" python3 -m verl.trainer.main \
    config="${TRAIN_CONFIG_PATH}" \
    algorithm.adv_estimator=grpo \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.rollout.method=interact \
    worker.rollout.on_policy=true \
    worker.rollout.env_config="${TMP_ENV_CONFIG}" \
    worker.rollout.tensor_parallel_size=1 \
    worker.rollout.gpu_memory_utilization=0.45 \
    worker.rollout.val_override_config.temperature="${TEMPERATURE}" \
    worker.rollout.val_override_config.top_p=1.0 \
    worker.rollout.val_override_config.n=1 \
    data.train_files="${EVAL_DATA_PATH}" \
    data.val_files="${EVAL_DATA_PATH}" \
    data.prompt_key=problem \
    data.answer_key=ground_truth \
    data.rollout_batch_size="${VAL_BATCH_SIZE}" \
    data.val_batch_size="${VAL_BATCH_SIZE}" \
    data.max_response_length="${MAX_RESPONSE_LEN}" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes=1 \
    trainer.total_epochs=0 \
    trainer.experiment_name="${OUTPUT_NAME}" \
    trainer.save_checkpoint_path="${OUTPUT_ROOT}/${OUTPUT_NAME}" \
    trainer.val_only=true \
    trainer.val_before_train=true \
    trainer.val_freq=-1 \
    trainer.save_freq=-1 \
    trainer.logger='["console"]' \
    2>&1 | tee "${LOG_FILE}"

# Step 4: Analyze results
echo "[ANALYSIS] Analyzing results..."
python3 "${PROJECT_ROOT}/scripts/analyze_eval_results.py" \
    --benchmark "${BENCHMARK}" \
    --results-dir "${RESULTS_DIR}" \
    --output "${OUTPUT_ROOT}/${OUTPUT_NAME}/analysis.txt" \
    2>&1 | tee -a "${LOG_FILE}"

echo ""
echo "DONE! Results: ${RESULTS_DIR}"
