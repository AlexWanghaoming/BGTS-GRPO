# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from contextlib import contextmanager
from typing import Any, List, Optional, Sequence, Union
import uuid

import numpy as np
import torch
import torch.distributed
from tensordict import TensorDict
from transformers import PreTrainedTokenizer, ProcessorMixin
from vllm import LLM, RequestOutput, SamplingParams

from ...protocol import DataProto
from ...utils import torch_functional as VF
from ...utils.dataset import process_image, process_video
from ...utils.torch_dtypes import PrecisionType
from .base import BaseRollout
from .config import RolloutConfig

from bgts.core_algos.build_tree_multiprocess import run_env
from bgts.core_algos.build_dataset import build_dataset
from bgts.core_algos.configs import Config, ModelConfig, AlgorithmConfig, MethodConfig, DatasetConfig
from omegaconf import OmegaConf



def _repeat_interleave(value: Union[torch.Tensor, np.ndarray], 
                       repeats: Union[int, list[int]]) -> Union[torch.Tensor, np.ndarray]:
    """
    沿第一个维度重复元素。
    支持 repeats 为整数（所有行重复相同次数）或数组（每行单独指定重复次数）。
    支持 Torch Tensor 和 Numpy Array，并自动处理类型和设备转换。
    """
    if isinstance(value, torch.Tensor):
        # --- PyTorch 分支 ---
        if isinstance(repeats, list):
            # 如果是 list，转换为 Tensor 并匹配设备
            repeats = torch.tensor(repeats, device=value.device)
        
        return value.repeat_interleave(repeats, dim=0)
    
    else:
        return np.repeat(value, repeats, axis=0)


def _get_logit_bias(processor: Optional[ProcessorMixin]) -> Optional[dict[int, float]]:
    # enforce vllm to not output image token
    # TODO: add video token
    if processor is not None and hasattr(processor, "image_token"):
        image_token_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
        return {image_token_id: -100}
    else:
        return None


def _process_multi_modal_data(
    multi_modal_data: dict[str, Any], min_pixels: int, max_pixels: int, video_fps: float
) -> dict[str, Any]:
    # may convert image path to image object
    images, videos = [], []
    if "images" in multi_modal_data:
        for image in multi_modal_data["images"]:
            images.append(process_image(image, min_pixels, max_pixels))

    if "videos" in multi_modal_data:
        for video in multi_modal_data["videos"]:
            videos.append(process_video(video, min_pixels, max_pixels, video_fps))

    if len(images) != 0:
        return {"image": images}

    if len(videos) != 0:
        return {"video": videos}

    return None


class vLLMRollout(BaseRollout):
    def __init__(
        self,
        model_path: str,
        config: RolloutConfig,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
    ):
        """A vLLM rollout. It requires the module is supported by the vllm.

        Args:
            module: module here follows huggingface APIs
            config: DictConfig
            tokenizer: the task/model tokenizer
        """
        super().__init__()
        self.rank = int(os.getenv("RANK", "0"))
        self.config = config
        self.pad_token_id = tokenizer.pad_token_id
        self.use_tqdm = (self.rank == 0) and (not config.disable_tqdm)
        if config.tensor_parallel_size > torch.distributed.get_world_size():
            raise ValueError("Tensor parallelism size should be less than world size.")

        if config.max_num_batched_tokens < config.prompt_length + config.response_length:
            raise ValueError("max_num_batched_tokens should be greater than prompt_length + response_length.")

        engine_kwargs = {}
        if processor is not None:  # only VLMs have processor
            engine_kwargs["disable_mm_preprocessor_cache"] = True
            if config.limit_images:
                engine_kwargs["limit_mm_per_prompt"] = {"image": config.limit_images}

        self.inference_engine = LLM(
            model=model_path,
            skip_tokenizer_init=False,
            trust_remote_code=config.trust_remote_code,
            load_format="dummy",
            dtype=PrecisionType.to_str(PrecisionType.to_dtype(config.dtype)),
            seed=config.seed,
            max_model_len=config.max_model_len or config.prompt_length + config.response_length,
            distributed_executor_backend="external_launcher",
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
            max_num_batched_tokens=config.max_num_batched_tokens,
            disable_log_stats=config.disable_log_stats,
            enforce_eager=config.enforce_eager,
            disable_custom_all_reduce=True,
            enable_chunked_prefill=config.enable_chunked_prefill,
            enable_sleep_mode=True,
            **engine_kwargs,
        )

        # Offload vllm model to reduce peak memory usage
        self.inference_engine.sleep(level=1)

        sampling_kwargs = {
            "max_tokens": config.response_length,
            "detokenize": False,
            "logit_bias": _get_logit_bias(processor),
        }
        default_sampling_params = SamplingParams()
        for key in config.to_dict().keys():
            if hasattr(default_sampling_params, key):
                sampling_kwargs[key] = getattr(config, key)

        print(f"Sampling params: {sampling_kwargs}.")
        self.sampling_params = SamplingParams(**sampling_kwargs)

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)

        yield
        # roll back to previous sampling params
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        # left-padded attention_mask
        input_ids: torch.Tensor = prompts.batch["input_ids"]  # (bs, prompt_length)
        attention_mask: torch.Tensor = prompts.batch["attention_mask"]
        position_ids: torch.Tensor = prompts.batch["position_ids"]
        eos_token_id: int = prompts.meta_info["eos_token_id"]
        batch_size = input_ids.size(0)

        non_tensor_batch = prompts.non_tensor_batch
        batch_raw_prompt_ids = non_tensor_batch.pop("raw_prompt_ids")
        batch_multi_modal_data = non_tensor_batch.pop("multi_modal_data", None)
        if batch_size != len(batch_raw_prompt_ids):
            raise RuntimeError("vllm sharding manager is not work properly.")

        if batch_multi_modal_data is not None:
            vllm_inputs = []
            for raw_prompt_ids, multi_modal_data in zip(batch_raw_prompt_ids, batch_multi_modal_data):
                vllm_inputs.append(
                    {
                        "prompt_token_ids": list(raw_prompt_ids),
                        "multi_modal_data": _process_multi_modal_data(
                            multi_modal_data,
                            prompts.meta_info["min_pixels"],
                            prompts.meta_info["max_pixels"],
                            prompts.meta_info["video_fps"],
                        ),
                    }
                )
        else:
            vllm_inputs = [{"prompt_token_ids": list(raw_prompt_ids)} for raw_prompt_ids in batch_raw_prompt_ids]

        # users can customize different sampling_params at different run
        with self.update_sampling_params(**prompts.meta_info):
            completions: list[RequestOutput] = self.inference_engine.generate(
                prompts=vllm_inputs, sampling_params=self.sampling_params, use_tqdm=self.use_tqdm
            )
            response_ids = [output.token_ids for completion in completions for output in completion.outputs]
            response_ids = VF.pad_2d_list_to_length(
                response_ids, self.pad_token_id, max_length=self.config.response_length
            ).to(input_ids.device)

            if self.sampling_params.n > 1:
                batch_size = batch_size * self.sampling_params.n
                input_ids = _repeat_interleave(input_ids, self.sampling_params.n)
                attention_mask = _repeat_interleave(attention_mask, self.sampling_params.n)
                position_ids = _repeat_interleave(position_ids, self.sampling_params.n)
                if batch_multi_modal_data is not None:
                    batch_multi_modal_data = _repeat_interleave(batch_multi_modal_data, self.sampling_params.n)

        sequence_ids = torch.cat([input_ids, response_ids], dim=-1)
        response_length = response_ids.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.view(1, -1).expand(batch_size, -1)
        if position_ids.ndim == 3:  # qwen2vl mrope: (batch_size, 4, seq_length)
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, position_ids.size(1), -1)

        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1 | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3 | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        response_mask = VF.get_response_mask(
            response_ids=response_ids, eos_token_id=eos_token_id, dtype=attention_mask.dtype
        )
        attention_mask = torch.cat((attention_mask, response_mask), dim=-1)

        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch = TensorDict(
            {
                "prompts": input_ids,
                "responses": response_ids,
                "input_ids": sequence_ids,  # here input_ids become the whole sentences
                "attention_mask": attention_mask,
                "response_mask": response_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )
        if batch_multi_modal_data is not None:
            non_tensor_batch = {"multi_modal_data": batch_multi_modal_data}
        else:
            non_tensor_batch = {}

        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=prompts.meta_info)



class BGTSRollout(BaseRollout):
    def __init__(
        self,
        model_path: str,
        config: RolloutConfig,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
    ):
        """A vLLM rollout. It requires the module is supported by the vllm.

        Args:
            module: module here follows huggingface APIs
            config: DictConfig
            tokenizer: the task/model tokenizer
        """
        super().__init__()
        self.rank = int(os.getenv("RANK", "0"))
        self.config = config
        self.pad_token_id = tokenizer.pad_token_id
        self.tokenizer = tokenizer
        self.use_tqdm = (self.rank == 0) and (not config.disable_tqdm)
        self._env_results_cleared = False  # track whether old result files have been removed
        if config.tensor_parallel_size > torch.distributed.get_world_size():
            raise ValueError("Tensor parallelism size should be less than world size.")

        if config.max_num_batched_tokens < config.prompt_length + config.response_length:
            raise ValueError("max_num_batched_tokens should be greater than prompt_length + response_length.")

        if self.config.on_policy:
            engine_kwargs = {}
            if processor is not None:  # only VLMs have processor
                engine_kwargs["disable_mm_preprocessor_cache"] = True
                if config.limit_images:
                    engine_kwargs["limit_mm_per_prompt"] = {"image": config.limit_images}

            self.inference_engine = LLM(
                model=model_path,
                skip_tokenizer_init=False,
                trust_remote_code=config.trust_remote_code,
                load_format="dummy",
                dtype=PrecisionType.to_str(PrecisionType.to_dtype(config.dtype)),
                seed=config.seed,
                max_model_len=config.max_model_len or config.prompt_length + config.response_length,
                distributed_executor_backend="external_launcher",
                tensor_parallel_size=config.tensor_parallel_size,
                gpu_memory_utilization=config.gpu_memory_utilization,
                max_num_batched_tokens=config.max_num_batched_tokens,
                disable_log_stats=config.disable_log_stats,
                enforce_eager=config.enforce_eager,
                disable_custom_all_reduce=True,
                enable_chunked_prefill=config.enable_chunked_prefill,
                enable_sleep_mode=True,
                **engine_kwargs,
            )

            # Offload vllm model to reduce peak memory usage
            self.inference_engine.sleep(level=1)
        else:
            pass

        sampling_kwargs = {
            "max_tokens": config.response_length,
            "detokenize": False,
            "logit_bias": _get_logit_bias(processor),
        }
        default_sampling_params = SamplingParams()
        for key in config.to_dict().keys():
            if hasattr(default_sampling_params, key):
                sampling_kwargs[key] = getattr(config, key)

        print(f"Sampling params: {sampling_kwargs}.")
        self.sampling_params = SamplingParams(**sampling_kwargs)

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)

        yield
        # roll back to previous sampling params
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)

    def prepare_input_data(self, prompts: List[str]):
        total_input_ids = []
        total_attention_mask = []
        total_position_ids = []
        total_raw_prompt_ids = []
        for prompt_str in prompts:
            messages = [{"role": "user", "content": prompt_str}]
            
            prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            model_inputs = self.tokenizer([prompt], add_special_tokens=False, return_tensors="pt")
            input_ids = model_inputs.pop("input_ids")[0]
            attention_mask = model_inputs.pop("attention_mask")[0]
            position_ids = torch.clip(attention_mask.cumsum(dim=0) - 1, min=0, max=None)  # (seq_length,)

            input_ids, attention_mask, position_ids = VF.postprocess_data(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                max_length=self.config.prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation="error",
            )

            raw_prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

            if len(raw_prompt_ids) > self.config.prompt_length:
                 raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.config.prompt_length}.")

            total_input_ids.append(input_ids)
            total_attention_mask.append(attention_mask)
            total_position_ids.append(position_ids)
            total_raw_prompt_ids.append(raw_prompt_ids)

        return total_input_ids, total_attention_mask, total_position_ids, total_raw_prompt_ids

    def cache_data(self, datas) -> None:
        save_dir = self.config.env_config.method.save_path
        if not save_dir:
            return
        os.makedirs(save_dir, exist_ok=True)
        
        save_path = os.path.join(save_dir, str(uuid.uuid4()) + ".jsonl")
        
        with open(save_path, "w") as f:
            for data in datas:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")

    def save_env_results(self, tree_datas) -> None:
        """Save per-environment results (env_path, reward, steps) for detailed analysis."""
        results_dir = self.config.env_config.method.results_path
        if not results_dir:
            return
        os.makedirs(results_dir, exist_ok=True)

        results = []
        for tree in tree_datas:
            env_path = tree.get("path", "")
            error = tree.get("_error", None)
            node_list = tree.get("node", [])

            if error or not node_list:
                results.append({
                    "env_path": env_path,
                    "reward": 0.0,
                    "steps": 0,
                    "error": error or "empty tree",
                })
                continue

            # Find terminal (leaf) nodes and take the reward from the deepest one
            # For eval with n=1/max_child=1/max_simulations=1, there is exactly one trail
            terminal_rewards = []
            max_depth = -1
            best_terminal = None
            for node in node_list:
                if node.get("terminal", False) and node.get("reward"):
                    depth = node.get("depth", 0)
                    if depth > max_depth:
                        max_depth = depth
                        best_terminal = node

            if best_terminal is not None:
                # reward is a list from back-propagation; final reward is the mean (single value for 1 sim)
                r = best_terminal["reward"]
                final_reward = float(sum(r) / len(r)) if r else 0.0
                steps = max_depth
            else:
                # No terminal node found (e.g., max steps reached)
                # Use max depth node's reward as fallback
                deepest = max(node_list, key=lambda n: n.get("depth", 0)) if node_list else None
                if deepest and deepest.get("reward"):
                    r = deepest["reward"]
                    final_reward = float(sum(r) / len(r)) if r else 0.0
                else:
                    final_reward = 0.0
                steps = deepest.get("depth", 0) if deepest else 0

            results.append({
                "env_path": env_path,
                "reward": final_reward,
                "steps": steps,
                "error": None,
            })

        save_path = os.path.join(results_dir, f"rank{self.rank}_env_results.jsonl")
        # On first call, truncate any stale file from a previous run.
        # Subsequent calls (multiple validation batches) append so all env results are kept.
        file_mode = "w" if not self._env_results_cleared else "a"
        with open(save_path, file_mode, encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        self._env_results_cleared = True


    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        # left-padded attention_mask
        input_ids: torch.Tensor = prompts.batch["input_ids"]  # (bs, prompt_length)
        attention_mask: torch.Tensor = prompts.batch["attention_mask"]
        position_ids: torch.Tensor = prompts.batch["position_ids"]
        eos_token_id: int = prompts.meta_info["eos_token_id"]
        batch_size = input_ids.size(0)

        non_tensor_batch = prompts.non_tensor_batch
        batch_raw_prompt_ids = non_tensor_batch.pop("raw_prompt_ids")
        batch_multi_modal_data = non_tensor_batch.pop("multi_modal_data", None)
        if batch_size != len(batch_raw_prompt_ids):
            raise RuntimeError("vllm sharding manager is not work properly.")

        if batch_multi_modal_data is not None:
            raise NotImplementedError("Multi-modal data is not supported yet.")
            
        if self.config.on_policy:
            # users can customize different sampling_params at different run
            with self.update_sampling_params(**prompts.meta_info):
                
                env_paths = non_tensor_batch.pop("env_path", None)
                assert env_paths is not None, "env_paths can't be None"
                # Remove old non-tensor keys that will be regenerated from online interaction.
                # chain_grpo expands each trajectory into multiple (prompt, response) pairs,
                # changing batch size, so stale keys from the input dataset must be discarded.
                non_tensor_batch.pop("rollout", None)
                non_tensor_batch.pop("problem", None)
                non_tensor_batch.pop("ground_truth", None)

                default_config = OmegaConf.structured(Config)

                # 这里仅做简单的识别，在n为1时启动验证
                if self.sampling_params.n > 1:
                    override_data = {
                        "model": {
                            "temperature": self.sampling_params.temperature, 
                            "top_p": self.sampling_params.top_p, 
                            "max_tokens": self.sampling_params.max_tokens
                        },
                        "algo": {
                            "max_child": self.sampling_params.n
                        },
                    }
                else:
                    override_data = {
                        "method": {
                            "algorithm": "mcts",
                        },
                        "model": {
                            "temperature": self.sampling_params.temperature, 
                            "top_p": self.sampling_params.top_p, 
                            "max_tokens": self.sampling_params.max_tokens
                        },
                        "algo": {
                            "max_child": self.sampling_params.n,
                            "max_simulations": 1,
                        },
                        "dataset": {
                            "build_method": "chain_grpo",
                        },
                    }

                
                override_config = OmegaConf.create(override_data)

                merged_config = OmegaConf.merge(default_config, self.config.env_config, override_config)

                OmegaConf.resolve(merged_config)

                config: Config = OmegaConf.to_object(merged_config)
                
                tree_datas = []
                for env_path in env_paths:
                    data = run_env(config, env_path, self.inference_engine)
                    tree_datas.append(data)
            
            self.cache_data(tree_datas)
            self.save_env_results(tree_datas)
            dataset, _ = build_dataset(tree_datas, config)
            batch_rollout_data = [item["rollout"] for item in dataset]

            # 注意offline数据直接提供了input，而online数据提供的是环境路径
            # 因此使用online生成数据时，应当替换原有的gen_batch(prompts: DataProto)
            # 如input_ids，attention_mask，position_ids等

            # 将输入处理成对应的格式
            prompt_str = [item["problem"] for item in dataset]
            new_input_ids, new_attention_mask, new_position_ids, new_raw_prompt_ids = self.prepare_input_data(prompts=prompt_str)
            
            input_ids = torch.stack(new_input_ids, dim=0).to(input_ids.device)
            attention_mask = torch.stack(new_attention_mask, dim=0).to(attention_mask.device)
            position_ids = torch.stack(new_position_ids, dim=0).to(position_ids.device)

            batch_size = input_ids.size(0)
            
        else:
            batch_rollout_data = non_tensor_batch.pop("rollout", None)

        # 不应该在这里筛选数据，应当在聚合时筛选
        # 假设batch_rollout_data[i]具有形式-list[list[response_text, reward]]
        # 或是list[list[list[tuple[prompt, response]], reward]]
        rollout_data_type = type(json.loads(batch_rollout_data[0])[0][0])

        # use local rollout data
        response_ids = []
        rewards = []
        uids = []
        if rollout_data_type == str:
            # 生成树搜索的uid
            uids = np.array(
                [str(uuid.uuid4()) for _ in range(batch_size)], dtype=object
            )

            for i in range(input_ids.size(0)):
                
                rollout_data = json.loads(batch_rollout_data[i])

                response = [item[0] for item in rollout_data]
                reward = np.array([item[1] for item in rollout_data])

                # Tokenize the output text
                response_tokens = [self.tokenizer.encode(item, add_special_tokens=False)[:self.config.response_length - 1] + [eos_token_id] for item in
                                response]

                response_ids.extend(response_tokens)
                rewards.append(reward)
            
            if self.sampling_params.n > 1:
                batch_size = batch_size * self.sampling_params.n
                input_ids = _repeat_interleave(input_ids, self.sampling_params.n)
                attention_mask = _repeat_interleave(attention_mask, self.sampling_params.n)
                position_ids = _repeat_interleave(position_ids, self.sampling_params.n)

                uids = np.repeat(uids, self.sampling_params.n)
                if batch_multi_modal_data is not None:
                    batch_multi_modal_data = _repeat_interleave(batch_multi_modal_data, self.sampling_params.n)
        
        elif rollout_data_type == list:
            prompt_str = []
            
            # repeat_times = []
            for i in range(batch_size):
                rollout_data = json.loads(batch_rollout_data[i])
                
                prompt_response_pairs = [item[0] for item in rollout_data]
                
                repeat = [len(item) for item in prompt_response_pairs]
                
                reward = np.array([item[1] for item in rollout_data])
                reward = np.repeat(reward, repeat)
                rewards.append(reward)

                # env_uid =  np.array(
                #     [str(uuid.uuid4())], dtype=object
                # )
                env_uid = str(uuid.uuid4())
                
                trail_uids = np.array(
                    [str(uuid.uuid4()) for _ in range(len(rollout_data))], dtype=object
                )

                # env_uid = np.repeat(env_uid, sum(repeat))
                trail_uids = np.repeat(trail_uids, repeat)
                
                batch_uids = [(env_uid, trail_uid) for trail_uid in trail_uids]
                uids.extend(batch_uids)
                
                # uids.append(np.column_stack((env_uid, trail_uids)))

                # repeat_times.append(sum(repeat))
                
                # 展开回答
                prompt_response_pairs = [item for group in prompt_response_pairs for item in group]
                
                # Tokenize the output text
                prompt_str.extend([item[0] for item in prompt_response_pairs])

                response_ids.extend([self.tokenizer.encode(item[1], add_special_tokens=False)[:self.config.response_length - 1] + [eos_token_id] for item in
                                prompt_response_pairs])
            
            # uids = np.concatenate(uids, axis=0)
            # uids = np.array(uids, dtype=object)
            
            new_input_ids, new_attention_mask, new_position_ids, new_raw_prompt_ids = self.prepare_input_data(prompts=prompt_str)
            
            new_input_ids = torch.stack(new_input_ids, dim=0).to(input_ids.device)
            new_attention_mask = torch.stack(new_attention_mask, dim=0).to(attention_mask.device)
            new_position_ids = torch.stack(new_position_ids, dim=0).to(position_ids.device)

            input_ids = new_input_ids
            attention_mask = new_attention_mask
            position_ids = new_position_ids
            batch_size = len(input_ids)


        rewards = np.concatenate(rewards, axis=0)
        response_ids = VF.pad_2d_list_to_length(
            response_ids, self.pad_token_id, max_length=self.config.response_length
        ).to(input_ids.device)


        sequence_ids = torch.cat([input_ids, response_ids], dim=-1)
        response_length = response_ids.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.view(1, -1).expand(batch_size, -1)
        if position_ids.ndim == 3:  # qwen2vl mrope: (batch_size, 4, seq_length)
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, position_ids.size(1), -1)

        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1 | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3 | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        response_mask = VF.get_response_mask(
            response_ids=response_ids, eos_token_id=eos_token_id, dtype=attention_mask.dtype
        )
        attention_mask = torch.cat((attention_mask, response_mask), dim=-1)

        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch = TensorDict(
            {
                "prompts": input_ids,
                "responses": response_ids,
                "input_ids": sequence_ids,  # here input_ids become the whole sentences
                "attention_mask": attention_mask,
                "response_mask": response_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )

        # if batch_multi_modal_data is not None:
        #     non_tensor_batch = {"multi_modal_data": batch_multi_modal_data}
        # else:
        #     non_tensor_batch = {}
        
        non_tensor_batch["rewards"] = list(rewards)
        non_tensor_batch["uid"] = uids
        non_tensor_batch["ground_truth"] = np.array(["example ground truth" for _ in range(batch_size)])
            # non_tensor_batch["repeats"] = repeat_times

        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=prompts.meta_info)

