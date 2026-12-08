set -x

# export VLLM_ATTENTION_BACKEND=XFORMERS

cd "$(dirname "$0")/.." || exit 1

#MODEL_PATH=Qwen/Qwen2.5-7B-Instruct

# AlfWorld cold-start model
# MODEL_PATH=downloads/huggingface/models/BGTS/qwen2-5-1-5b-alfworld_sft
MODEL_PATH=${MODEL_PATH:-downloads/huggingface/models/BGTS/qwen2-5-1-5b-webshop-sft}

OUTPUT_NAME=webshop-batchsize-128

DATA_PATH=datasets/webshop

ENV_CONFIG_PATH=examples/env_config.yaml

# system is writen in the program
#SYSTEM_PROMPT="""You are a helpful assistant."""

CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m verl.trainer.main \
    config=examples/config.yaml \
    algorithm.adv_estimator=grpo \
    worker.actor.model.model_path=${MODEL_PATH} \
    data.train_files=${DATA_PATH}@train \
    data.val_files=${DATA_PATH}@test \
    trainer.n_gpus_per_node=4 \
    trainer.experiment_name=${OUTPUT_NAME} \
    trainer.save_checkpoint_path=saves/${OUTPUT_NAME} \
    worker.rollout.method=interact \
    worker.rollout.on_policy=True \
    worker.rollout.env_config=${ENV_CONFIG_PATH} \

