# BGTS：面向长程任务规划的 Beam Guided Tree Search

[English](README.md) | **简体中文**

## Overview

本仓库为AAAI 2027 论文: Depth-Balanced Tree Search for Group-Based Reinforcement Learning in Long-Horizon Task Planning 的官方仓库。BGTS-GRPO 用于训练在 ALFWorld 和 WebShop 中执行长程任务的语言智能体。束引导树搜索（BGTS）在每一层按子树平均价值（SAV）对分支排序，只扩展少数父节点，从而能在同一状态下采齐一组候选动作，也能覆盖任务后期的决策。实验中，**在相同的 rollout 预算下（每个任务 15 至 30 次），BGTS 比 MCTS 生成了更多可用于 GRPO 训练的完整样本组**。离线 GRPO 再筛选出组内回报差异足够大的样本组，学习在相同状态下优先选择哪些动作。


<p align="center">
  <a href="misc/Figure1.pdf"><img src="misc/Figure1.png" width="75%" alt="图 1. MCTS 与 BGTS 在 15 次 rollout 下采集的样本组"></a>
</p>

1. 启动环境 API 与模型推理 API；
2. 运行树搜索并生成 GRPO 数据；
3. 使用合成数据执行离线 GRPO 训练。
4. 导出 checkpoint 并在独立测试任务上评估。

> 环境 API 和模型 API 是两个不同的服务。ALFWorld 环境默认监听 `36001`，WebShop 环境默认监听 `3000`，OpenAI 兼容的模型 API 默认监听 `8000`。`MODEL_BASE_URL` 必须指向模型服务，不能指向环境服务。
## 0. 安装项目与启动模型 API
建议在独立 Python 环境中安装项目依赖：
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```
请将训练/下载好的 Qwen2.5-1.5B SFT 权重放在仓库的 `downloads/huggingface/models/BGTS/` 下。ALFWorld 使用子目录 `qwen2-5-1-5b-alfworld_sft`，WebShop 使用 `qwen2-5-1-5b-webshop-sft`。

数据合成需要一个 OpenAI 兼容的模型 API。以 vLLM 为例：
```bash
export MODEL_NAME=qwen2-5-1-5b-alfworld_sft
export MODEL_PATH="downloads/huggingface/models/BGTS/$MODEL_NAME"

vllm serve "${MODEL_PATH}" \
  --served-model-name "${MODEL_NAME}" \
  --host 0.0.0.0 \
  --port 8000
```
后续脚本默认使用 `http://127.0.0.1:8000/v1`。远程部署时设置：
```bash
export MODEL_BASE_URL=http://MODEL_HOST:8000/v1
export API_KEY=empty
```
测试一下：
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
如需自行微调初始策略，可参考 [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory)。

## 1. 启动仿真环境

每个仿真服务各用一个终端，在仓库根目录运行。

### ALFWorld

```bash
cd alfworld-api
uv venv --python 3.9
source .venv/bin/activate
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
bash setup.sh
alfworld --host 127.0.0.1 --port 36001
```

在另一个终端验证服务。

```bash
curl -fsS 'http://127.0.0.1:36001/env_path?env_split=test'
```

### WebShop

1. 从 BGTS 仓库根目录克隆官方仿真器。

   ```bash
   git clone https://github.com/princeton-nlp/WebShop.git webshop
   cd webshop
   ```

2. 创建独立的 Conda 环境。安装脚本会安装 Java 11 等依赖，下载 small 商品库和任务指令，并构建 Lucene 索引。

   ```bash
   conda create -y -n webshop python=3.8.13
   conda activate webshop
   bash setup.sh -d small
   ```

3. 确认商品、属性和索引文件已生成，然后启动仿真器，保持此终端运行。

   ```bash
   test -s data/items_shuffle_1000.json && test -s data/items_ins_v2_1000.json && test -s data/items_human_ins.json && ls search_engine/indexes/segments_* && bash run_dev.sh
   ```

4. 在另一个终端请求一个固定任务，验证服务。

   ```bash
   curl -fsS http://127.0.0.1:3000/fixed_0
   ```

## 2. 采样搜索树

在已激活的 BGTS 环境中运行，保持推理与仿真服务在线。运行 WebShop 时将 `alfworld` 替换为 `webshop`。三个步骤使用同一个运行名，每次新实验请更换 `demo`。

```bash
bash examples/bgts.sh sample alfworld demo
```

## 3. 离线 GRPO 训练

默认使用 GPU 0、1。如果推理服务占用训练卡，请先释放显存。

```bash
bash examples/bgts.sh train alfworld demo
```

## 4. 评估独立测试集

默认导出最近保存的 checkpoint，可通过 `STEP` 选择其他步数。WebShop small 示例使用 10 个独立目标采样（fixed_3 至 fixed_12），另用 3 个目标评估（fixed_0 至 fixed_2）。

```bash
bash examples/bgts.sh eval alfworld demo
```

## 5. 代码入口

- BGTS 搜索实现：[beam_search.py](bgts/core_algos/beam_search.py)
- 搜索树转训练数据：[build_dataset.py](bgts/core_algos/build_dataset.py)
- 离线 GRPO：[offline_train.sh](examples/offline_train.sh)
- 测试集评估：[eval.sh](examples/eval.sh)
