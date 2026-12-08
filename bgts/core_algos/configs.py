from dataclasses import dataclass, field
from typing import Optional, Callable, Any
from enum import Enum
from functools import lru_cache

from omegaconf import OmegaConf


class EnvName(str, Enum):
    alfworld = "alfworld"
    webshop = "webshop"

class Algorithm(str, Enum):
    mcts = "mcts"
    complete_mcts = "complete_mcts"
    beam_search = "beam_search"
    two_level_beam = "two_level_beam"
    self_eval_beam = "self_eval_beam"
    best_first_tree_search = "best_first_tree_search"
    coat = "coat"
    mc_nest = "mc_nest"
    tree_rpo = "tree_rpo"
    bmcts = "bmcts"

class DataSplit(str, Enum):
    train = "train"
    test = "test"

class BuildMethod(str, Enum):
    sft = "sft"
    grpo = "grpo"
    chain_grpo = "chain_grpo"

@dataclass
class EnvConfig:
    env_num: Optional[int] = None
    data_split: Optional[DataSplit] = None
    restart: bool = False
    env_paths: list[str] = field(default_factory=list)

@dataclass
class AlgorithmConfig:
    max_simulations: int = 50
    max_child: int = 4
    beam_size: int = 2
    max_depth: int = 15
    use_fewshot: bool = False
    workers: int = 1
    expand_branch: int = 1
    self_eval_lambda: float = 0.5
    self_eval_temperature: float = 0.0
    self_eval_temperature_decay: float = 1.0
    self_eval_top_logprobs: int = 20
    self_eval_seed: Optional[int] = None
    best_first_action_samples: int = 20
    best_first_value_samples: int = 20
    best_first_termination_threshold: float = 1.0
    coat_beta: float = 0.1
    coat_exploration_weight: float = 1.0
    coat_memory_max_tokens: int = 128
    coat_stop_on_success: bool = False
    mc_nest_policy: str = "importance"
    mc_nest_exploration: float = 1.0
    mc_nest_epsilon: float = 1e-10
    mc_nest_reward_limit: int = 95
    mc_nest_reward_penalty: int = 5
    mc_nest_aux_max_tokens: int = 256
    mc_nest_initialization: str = "zero_shot"
    mc_nest_seed: Optional[int] = None
    bmcts_simulation_limit: int = 10
    bmcts_exploration: float = 1.4
    bmcts_seed: Optional[int] = None

@dataclass
class MethodConfig:
    env_name: EnvName = EnvName.alfworld
    algorithm: Algorithm = Algorithm.mcts
    save_path: str = ''
    log_path: str = ''
    results_path: str = ''

@dataclass
class ModelConfig:
    base_url: str = ''
    api_key: str = 'EMPTY'
    model_name: str = ''
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 1024
    stop: Optional[str] = None

@dataclass
class DatasetConfig:
    tree_rpo_min_range: float = 0.1
    min_std: float = 0.0
    max_trail: int = 2
    build_method: BuildMethod = BuildMethod.grpo


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    method: MethodConfig = field(default_factory=MethodConfig)
    algo: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    coat_model: ModelConfig = field(default_factory=ModelConfig)
    mc_nest_model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)


def _load_alfworld_env():
    from ..env_alfworld import (
        AlfWorldPrompt, ALFNode, alfworld_error_ob,
        load_alfworld_env_path,
    )
    return {
        "prompt_cls": AlfWorldPrompt,
        "node_cls": ALFNode,
        "error_ob": alfworld_error_ob,
        "load_path_fn": load_alfworld_env_path,
    }


def _load_webshop_env():
    from ..env_webshop import (
        WebShopPrompt, WebshopNode, webshop_error_ob,
        load_webshop_env_path,
    )
    return {
        "prompt_cls": WebShopPrompt,
        "node_cls": WebshopNode,
        "error_ob": webshop_error_ob,
        "load_path_fn": load_webshop_env_path,
    }


_ENV_REGISTRY: dict[str, Callable[[], dict[str, Any]]] = {
    EnvName.alfworld.value: _load_alfworld_env,
    EnvName.webshop.value: _load_webshop_env,
}


@lru_cache(maxsize=None)
def _get_env_modules(env_name: str) -> dict[str, Any]:
    if env_name not in _ENV_REGISTRY:
        raise ValueError(f"No such env: {env_name}")
    return _ENV_REGISTRY[env_name]()


def _load_mcts_algorithm():
    from .mcts import MCTS
    return MCTS

def _load_complete_mcts_algorithm():
    from .mcts import CompleteMCTS
    return CompleteMCTS

def _load_beam_search_algorithm():
    from .beam_search import BeamSearch
    return BeamSearch

def _load_two_level_beam_algorithm():
    from .two_level_beam import TwoLevelBeamSearch
    return TwoLevelBeamSearch

def _load_self_eval_beam_algorithm():
    from .self_eval_beam import SelfEvalBeamSearch
    return SelfEvalBeamSearch

def _load_best_first_tree_search_algorithm():
    from .best_first_tree_search import BestFirstTreeSearch
    return BestFirstTreeSearch

def _load_coat_algorithm():
    from .coat import CoAT
    return CoAT


def _load_mc_nest_algorithm():
    from .mc_nest import MCNEST
    return MCNEST


def _load_tree_rpo_algorithm():
    from .tree_rpo import TreeRPO
    return TreeRPO


def _load_bmcts_algorithm():
    from .bmcts import BMCTS
    return BMCTS


_ALGORITHM_REGISTRY: dict[str, Callable[[], type]] = {
    Algorithm.mcts.value: _load_mcts_algorithm,
    Algorithm.complete_mcts.value: _load_complete_mcts_algorithm,
    Algorithm.beam_search.value: _load_beam_search_algorithm,
    Algorithm.two_level_beam.value: _load_two_level_beam_algorithm,
    Algorithm.self_eval_beam.value: _load_self_eval_beam_algorithm,
    Algorithm.best_first_tree_search.value: _load_best_first_tree_search_algorithm,
    Algorithm.coat.value: _load_coat_algorithm,
    Algorithm.mc_nest.value: _load_mc_nest_algorithm,
    Algorithm.tree_rpo.value: _load_tree_rpo_algorithm,
    Algorithm.bmcts.value: _load_bmcts_algorithm,
}


@lru_cache(maxsize=None)
def get_algorithm_class(algorithm_name: str) -> type:
    if algorithm_name not in _ALGORITHM_REGISTRY:
        raise ValueError(f"No such algorithm: {algorithm_name}")
    return _ALGORITHM_REGISTRY[algorithm_name]()


def build_config() -> Config:
    cli_args = OmegaConf.from_cli()

    default_config = OmegaConf.structured(Config)

    if hasattr(cli_args, "config"):
        config_path = cli_args.pop("config", None)
        file_config = OmegaConf.load(config_path)
        default_config = OmegaConf.merge(default_config, file_config)

    merged_config = OmegaConf.merge(default_config, cli_args)
    OmegaConf.resolve(merged_config)

    config: Config = OmegaConf.to_object(merged_config)
    config = set_derived_fields(config)

    return config


def load_env_path(config: Config):
    env_modules = _get_env_modules(config.method.env_name)
    load_path_fn = env_modules["load_path_fn"]
    return load_path_fn(
        data_split=config.env.data_split,
        env_num=config.env.env_num,
        save_path=config.method.save_path,
        restart=config.env.restart,
    )


def set_derived_fields(config: Config):
    if not config.env.env_paths:
        config.env.env_paths = load_env_path(config)
    return config


def get_env_functions(config: Config):
    env_modules = _get_env_modules(config.method.env_name)
    return (
        env_modules["prompt_cls"],
        env_modules["node_cls"],
        env_modules["error_ob"],
    )
