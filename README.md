# BGTS: Beam-Guided Tree Search for Long-Horizon Task Planning

**English** | [简体中文](README.zh-CN.md)

## Overview

This is the official repository for the AAAI 2027 paper *Depth-Balanced Tree Search for Group-Based Reinforcement Learning in Long-Horizon Task Planning*.

BGTS-GRPO trains language agents for long-horizon tasks in ALFWorld and WebShop. At each depth, Beam-Guided Tree Search (BGTS) ranks branches by subtree-averaged value (SAV) and expands a limited number of parents. This lets it collect a full group of candidate actions from the same state, including states reached late in a task. In our experiments, **BGTS produced more complete GRPO training groups than MCTS at the same rollout budget** (15–30 rollouts per task). Offline GRPO then uses groups with sufficient variation in returns to learn which actions to favor.

<p align="center">
  <a href="misc/Figure1.pdf"><img src="misc/Figure1.png" width="75%" alt="Figure 1. Groups collected by MCTS and BGTS with 15 rollouts"></a>
</p>

1. Starting the environment API and model inference API.
2. Running tree search to generate GRPO data.
3. Training with offline GRPO on the synthesized data.
4. Exporting the checkpoint and evaluating it on the held-out test tasks.

> The environment API and model API are separate services. By default, the ALFWorld environment listens on port `36001`, the WebShop environment on port `3000`, and the OpenAI-compatible model API on port `8000`. `MODEL_BASE_URL` must point to the model service, not the environment service.

## 0. Install BGTS and Start the Model API

We recommend installing the project dependencies in a dedicated Python environment:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```

After training or downloading the Qwen2.5-1.5B SFT weights, place them under `downloads/huggingface/models/BGTS/`. Use the subdirectory `qwen2-5-1-5b-alfworld_sft` for ALFWorld or `qwen2-5-1-5b-webshop-sft` for WebShop.

Data synthesis requires an OpenAI-compatible model API. For example, to serve a model with vLLM:

```bash
export MODEL_NAME=qwen2-5-1-5b-alfworld_sft
export MODEL_PATH="downloads/huggingface/models/BGTS/$MODEL_NAME"

vllm serve "${MODEL_PATH}" \
  --served-model-name "${MODEL_NAME}" \
  --host 0.0.0.0 \
  --port 8000
```

The scripts use `http://127.0.0.1:8000/v1` by default. For a remote deployment, set:

```bash
export MODEL_BASE_URL=http://MODEL_HOST:8000/v1
export API_KEY=empty
```

Test the model API:

```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data '{
    "model": "qwen2-5-1-5b-alfworld_sft",
    "messages": [
      {
        "role": "user",
        "content": "Move a pan and knife to the counter"
      }
    ]
  }'
```

To fine-tune your own initial policy, see [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory).

## 1. Start the simulators

Open a separate terminal at the repository root for each simulator.

### ALFWorld

```bash
cd alfworld-api
uv venv --python 3.9
source .venv/bin/activate
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
bash setup.sh
alfworld --host 127.0.0.1 --port 36001
```

Check from another terminal.

```bash
curl -fsS 'http://127.0.0.1:36001/env_path?env_split=test'
```

### WebShop

1. Clone the official simulator from the BGTS root.

   ```bash
   git clone https://github.com/princeton-nlp/WebShop.git webshop
   cd webshop
   ```

2. Create a dedicated Conda environment. The setup script installs dependencies including Java 11, downloads the small product catalog and instructions, and builds the Lucene index.

   ```bash
   conda create -y -n webshop python=3.8.13
   conda activate webshop
   bash setup.sh -d small
   ```

3. Check the files and index, then start the simulator. Keep this terminal open.

   ```bash
   test -s data/items_shuffle_1000.json && test -s data/items_ins_v2_1000.json && test -s data/items_human_ins.json && ls search_engine/indexes/segments_* && bash run_dev.sh
   ```

4. From another terminal, request a fixed goal.

   ```bash
   curl -fsS http://127.0.0.1:3000/fixed_0
   ```

## 2. Sample search trees

Use the activated BGTS environment with both services running. Replace `alfworld` with `webshop` for WebShop. Use the same run name for all three steps and choose a fresh name for each experiment.

```bash
bash examples/bgts.sh sample alfworld demo
```

## 3. Train with offline GRPO

Training uses GPUs 0 and 1 by default. Release the inference service if it occupies the training GPUs.

```bash
bash examples/bgts.sh train alfworld demo
```

## 4. Evaluate the held-out test set

Evaluation exports the last checkpoint by default. Set `STEP` to select another. WebShop small uses 10 distinct goals for sampling (fixed_3–fixed_12) and 3 for evaluation (fixed_0–fixed_2).

```bash
bash examples/bgts.sh eval alfworld demo
```

## 5. Code entry points

- BGTS search: [beam_search.py](bgts/core_algos/beam_search.py)
- Search trees to training data: [build_dataset.py](bgts/core_algos/build_dataset.py)
- Offline GRPO: [offline_train.sh](examples/offline_train.sh)
- Held-out evaluation: [eval.sh](examples/eval.sh)
