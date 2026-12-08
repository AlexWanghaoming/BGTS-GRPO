#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$(pwd)}
BENCHMARK=${BENCHMARK:-alfworld}
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the cold-start model or checkpoint}
TREE_DATA_PATH=${TREE_DATA_PATH:?Set TREE_DATA_PATH to the synthesized tree JSONL file}
ALGO=${ALGO:-mcts}
ENV_CONFIG_PATH=${ENV_CONFIG_PATH:-"${PROJECT_ROOT}/examples/env_config.yaml"}
TRAIN_CONFIG_PATH=${TRAIN_CONFIG_PATH:-"${PROJECT_ROOT}/examples/config.yaml"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"${PROJECT_ROOT}/saves"}
DATA_ROOT=${DATA_ROOT:-"${PROJECT_ROOT}/dataset"}
GPU_IDS=${GPU_IDS:-0,1,2,3}
N_GPUS=$(echo "$GPU_IDS" | awk -F',' '{print NF}')

# ---- Training Hyperparams (overrides for alfworld to prevent OOM) ----
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-512}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-64}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
MICRO_BATCH_UPDATE=${MICRO_BATCH_UPDATE:-1}
MICRO_BATCH_EXPERIENCE=${MICRO_BATCH_EXPERIENCE:-2}
ROLLOUT_N=${ROLLOUT_N:-4}
ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.3}
LR=${LR:-1.0e-6}
KL_COEF=${KL_COEF:-1.0e-3}
ROLLOUT_TP=${ROLLOUT_TP:-1}

if [[ "${BENCHMARK}" != "alfworld" && "${BENCHMARK}" != "webshop" ]]; then
    echo "BENCHMARK must be 'alfworld' or 'webshop'." >&2
    exit 2
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TREE_BASENAME=$(basename "$TREE_DATA_PATH" .jsonl)
DATA_TS=$(echo "$TREE_BASENAME" | grep -oP '\d{8}_\d{6}(?=\.jsonl$)' || echo "$TIMESTAMP")
TRAIN_MODEL=$(basename "$MODEL_PATH")
OUTPUT_NAME=${OUTPUT_NAME:-"${BENCHMARK}-${ALGO}-${TRAIN_MODEL}-${DATA_TS}"}

DATA_PATH="${DATA_ROOT}/${BENCHMARK}/${TIMESTAMP}"
TRAIN_PATH="${DATA_PATH}/train.parquet"
TEST_PATH="${DATA_PATH}/test.parquet"
mkdir -p "${DATA_PATH}" "${OUTPUT_ROOT}"

echo "========================================"
echo "BGTS Offline GRPO Training"
echo "========================================"
echo "Benchmark:    ${BENCHMARK}"
echo "Algorithm:    ${ALGO}"
echo "Model:        ${MODEL_PATH}"
echo "Tree data:    ${TREE_DATA_PATH}"
echo "Output name:  ${OUTPUT_NAME}"
echo "Output dir:   ${OUTPUT_ROOT}/${OUTPUT_NAME}"
echo "GPUs:         ${GPU_IDS} (${N_GPUS})"
echo "========================================"

python3 -m bgts.core_algos.build_dataset \
    --config_path "${ENV_CONFIG_PATH}" \
    --input_path "${TREE_DATA_PATH}" \
    --env_name "${BENCHMARK}" \
    --save_path "${TRAIN_PATH}" \
    --no_swanlab

cp "${TRAIN_PATH}" "${TEST_PATH}"

TRAIN_LOG="${PROJECT_ROOT}/run_logs/train_${OUTPUT_NAME}_${TIMESTAMP}.log"
mkdir -p "$(dirname "$TRAIN_LOG")"
echo "[TRAIN] Log: $TRAIN_LOG"

CUDA_VISIBLE_DEVICES="${GPU_IDS}" python3 -m verl.trainer.main \
    config="${TRAIN_CONFIG_PATH}" \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_loss=true \
    algorithm.kl_coef="${KL_COEF}" \
    algorithm.online_filtering=true \
    algorithm.filter_key=overall \
    algorithm.filter_type=std \
    algorithm.filter_low=0.10 \
    algorithm.filter_high=10.0 \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.actor.model.enable_gradient_checkpointing=true \
    worker.actor.model.trust_remote_code=false \
    worker.actor.global_batch_size="${GLOBAL_BATCH_SIZE}" \
    worker.actor.micro_batch_size_per_device_for_update="${MICRO_BATCH_UPDATE}" \
    worker.actor.micro_batch_size_per_device_for_experience="${MICRO_BATCH_EXPERIENCE}" \
    worker.actor.max_grad_norm=1.0 \
    worker.actor.optim.lr="${LR}" \
    worker.actor.optim.weight_decay=0.01 \
    worker.actor.fsdp.enable_full_shard=true \
    worker.actor.fsdp.enable_cpu_offload=false \
    worker.actor.fsdp.enable_rank0_init=true \
    worker.actor.offload.offload_params=true \
    worker.actor.offload.offload_optimizer=true \
    worker.actor.padding_free=true \
    worker.actor.dynamic_batching=true \
    worker.rollout.method=interact \
    worker.rollout.on_policy=false \
    worker.rollout.env_config="${ENV_CONFIG_PATH}" \
    worker.rollout.n="${ROLLOUT_N}" \
    worker.rollout.temperature=1.0 \
    worker.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM}" \
    worker.rollout.tensor_parallel_size="${ROLLOUT_TP}" \
    worker.rollout.val_override_config.temperature=0.6 \
    worker.rollout.val_override_config.top_p=0.95 \
    worker.rollout.val_override_config.n=1 \
    worker.ref.fsdp.enable_full_shard=true \
    worker.ref.fsdp.enable_cpu_offload=true \
    worker.ref.offload.offload_params=false \
    data.train_files="${TRAIN_PATH}" \
    data.val_files="${TEST_PATH}" \
    data.prompt_key=problem \
    data.answer_key=ground_truth \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.rollout_batch_size="${ROLLOUT_BATCH_SIZE}" \
    data.val_batch_size=8 \
    data.format_prompt=./examples/format_prompt/blank.jinja \
    data.shuffle=true \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes=1 \
    trainer.total_epochs=1 \
    trainer.experiment_name="${OUTPUT_NAME}" \
    trainer.project_name=bgts-offline-grpo \
    trainer.logger='["console", "swanlab"]' \
    trainer.save_freq=10 \
    trainer.save_limit=30 \
    trainer.save_checkpoint_path="${OUTPUT_ROOT}/${OUTPUT_NAME}" \
    trainer.val_freq=-1 \
    trainer.val_before_train=false \
    2>&1 | tee "${TRAIN_LOG}"

echo ""
echo "DONE! Checkpoints: ${OUTPUT_ROOT}/${OUTPUT_NAME}"
