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
"""
Rollout config
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, List, Union
from omegaconf import OmegaConf, DictConfig, ListConfig
from bgts.core_algos.configs import Config as bgts_config


@dataclass
class RolloutConfig:
    # 是否使用交互环境，选项：vllm, interact
    method: str = "vllm"
    # 是否需要在线生成数据
    on_policy: bool = True
    # 交互环境的配置或配置路径
    env_config: Any = None
    
    n: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int = 1
    limit_images: int = 0
    dtype: str = "bf16"
    gpu_memory_utilization: float = 0.6
    ignore_eos: bool = False
    enforce_eager: bool = False
    enable_chunked_prefill: bool = False  # only for v0 engine
    tensor_parallel_size: int = 2
    max_model_len: Optional[int] = None
    max_num_batched_tokens: int = 8192
    disable_log_stats: bool = True
    disable_tqdm: bool = False
    val_override_config: dict[str, Any] = field(default_factory=dict)
    # below are auto keys
    prompt_length: int = field(default=-1, init=False)
    response_length: int = field(default=-1, init=False)
    trust_remote_code: bool = field(default=False, init=False)


    def post_init(self):
        default_config = OmegaConf.structured(bgts_config)

        # 自动读取环境配置
        if self.env_config is not None:
            if isinstance(self.env_config, str):
                # Load from yaml file path
                env_config = OmegaConf.load(self.env_config)
                default_config = OmegaConf.merge(default_config, env_config)
            else:
                # Dict or DictConfig: merge as overrides
                env_config = OmegaConf.create(self.env_config)
                default_config = OmegaConf.merge(default_config, env_config)
        
        self.env_config: bgts_config = OmegaConf.to_object(default_config)

            
    def to_dict(self):
        return asdict(self)
