#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATAS_DIR=${DATAS_DIR:-"${ROOT_DIR}/datas"}
DATA_ROOT=${DATA_ROOT:-"${ROOT_DIR}/dataset"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"${ROOT_DIR}/saves"}
BENCHMARK=${BENCHMARK:-alfworld}
MODEL_PATH=${MODEL_PATH:?"Set MODEL_PATH to the cold-start model"}
GPU_IDS=${GPU_IDS:-0,1,2,3}
N_GPUS=$(awk -F',' '{print NF}' <<< "${GPU_IDS}")

ENV_CONFIG="${ROOT_DIR}/examples/env_config.yaml"
TRAIN_CONFIG="${ROOT_DIR}/examples/config.yaml"
EVAL_DATA="${DATA_ROOT}/${BENCHMARK}/test_eval.parquet"
RUN_ID=$(date +%Y%m%d_%H%M%S)
RAY_TMPDIR=${BGTS_RAY_TMPDIR:-"$(python3 -c 'import tempfile; print(tempfile.gettempdir())')/$(id -un)/bgts-ray-${RUN_ID}"}
tmp_env_config=""

export RAY_ADDRESS="${BGTS_RAY_ADDRESS:-local}"
export RAY_TMPDIR

cleanup() {
    if [[ -n "${tmp_env_config}" ]]; then
        rm -f "${tmp_env_config}"
    fi
}
trap cleanup EXIT

cd "${ROOT_DIR}"

if [[ "${BENCHMARK}" != "alfworld" && "${BENCHMARK}" != "webshop" ]]; then
    echo "BENCHMARK must be 'alfworld' or 'webshop'." >&2
    exit 2
fi

shopt -s nullglob
jsonl_files=("${DATAS_DIR}"/*.jsonl)
if (( ${#jsonl_files[@]} == 0 )); then
    echo "No JSONL files found in ${DATAS_DIR}" >&2
    exit 1
fi

mkdir -p \
    "${DATA_ROOT}/${BENCHMARK}" \
    "${OUTPUT_ROOT}" \
    "${ROOT_DIR}/run_logs" \
    "${RAY_TMPDIR}"
chmod 700 "${RAY_TMPDIR}"
if [[ ! -f "${EVAL_DATA}" ]]; then
    python3 scripts/create_test_dataset.py \
        --benchmark "${BENCHMARK}" \
        --output "${EVAL_DATA}"
fi

for tree_data in "${jsonl_files[@]}"; do
    data_name=$(basename "${tree_data}" .jsonl)
    output_name="${BENCHMARK}-${data_name}-${RUN_ID}"
    train_dir="${OUTPUT_ROOT}/${output_name}"
    data_dir="${DATA_ROOT}/${BENCHMARK}/${output_name}"
    train_data="${data_dir}/train.parquet"
    test_data="${data_dir}/test.parquet"
    train_log="${ROOT_DIR}/run_logs/train_${output_name}.log"

    echo "===== ${data_name}: build dataset ====="
    mkdir -p "${data_dir}"
    python3 -m bgts.core_algos.build_dataset \
        --config_path "${ENV_CONFIG}" \
        --input_path "${tree_data}" \
        --env_name "${BENCHMARK}" \
        --save_path "${train_data}" \
        --no_swanlab
    cp "${train_data}" "${test_data}"

    echo "===== ${data_name}: train ====="
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" python3 -m verl.trainer.main \
        config="${TRAIN_CONFIG}" \
        worker.actor.model.model_path="${MODEL_PATH}" \
        worker.actor.micro_batch_size_per_device_for_update=1 \
        worker.actor.micro_batch_size_per_device_for_experience=2 \
        worker.rollout.method=interact \
        worker.rollout.on_policy=false \
        worker.rollout.env_config="${ENV_CONFIG}" \
        data.train_files="${train_data}" \
        data.val_files="${test_data}" \
        data.max_prompt_length=1024 \
        data.max_response_length=512 \
        trainer.n_gpus_per_node="${N_GPUS}" \
        trainer.save_checkpoint_path="${train_dir}" \
        2>&1 | tee "${train_log}"

    actor_path=$(python3 -c \
        'import json, sys; print(json.load(open(sys.argv[1]))["last_actor_path"])' \
        "${train_dir}/checkpoint_tracker.json")

    echo "===== ${data_name}: merge checkpoint ====="
    python3 scripts/model_merger.py --local_dir "${actor_path}"

    eval_dir="${OUTPUT_ROOT}/${output_name}-eval"
    results_dir="${eval_dir}/results"
    eval_log="${eval_dir}/eval.log"
    mkdir -p "${results_dir}"

    tmp_env_config=$(mktemp --suffix=.yaml -t "bgts_eval_${BENCHMARK}_XXXXXX")
    python3 - "${ENV_CONFIG}" "${tmp_env_config}" "${BENCHMARK}" "${results_dir}" <<'PY'
import sys
import yaml

source, target, benchmark, results_dir = sys.argv[1:]
with open(source) as f:
    config = yaml.safe_load(f)
config["method"]["env_name"] = benchmark
config["method"]["save_path"] = ""
config["method"]["log_path"] = ""
config["method"]["results_path"] = results_dir
config["env"]["data_split"] = "test"
config["env"]["restart"] = False
with open(target, "w") as f:
    yaml.safe_dump(config, f, default_flow_style=False)
PY

    echo "===== ${data_name}: evaluate ====="
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" python3 -m verl.trainer.main \
        config="${TRAIN_CONFIG}" \
        worker.actor.model.model_path="${actor_path}/huggingface" \
        worker.rollout.method=interact \
        worker.rollout.env_config="${tmp_env_config}" \
        worker.rollout.val_override_config.temperature=0.0 \
        data.train_files="${EVAL_DATA}" \
        data.val_files="${EVAL_DATA}" \
        data.max_response_length=2048 \
        data.val_batch_size=8 \
        trainer.n_gpus_per_node="${N_GPUS}" \
        trainer.total_epochs=0 \
        trainer.save_checkpoint_path="${eval_dir}" \
        trainer.val_only=true \
        trainer.val_before_train=true \
        2>&1 | tee "${eval_log}"

    python3 scripts/analyze_eval_results.py \
        --benchmark "${BENCHMARK}" \
        --results-dir "${results_dir}" \
        --output "${eval_dir}/analysis.txt" \
        2>&1 | tee -a "${eval_log}"

    rm -f "${tmp_env_config}"
    tmp_env_config=""
done
