import json
import random
import math
import argparse
import os
import time
from typing import List

from omegaconf import OmegaConf

from ..env_alfworld import alfworld_error_ob
from ..env_webshop import webshop_error_ob

from .configs import Config
from .util import (
    load_data, generate_prompts, create_prompt, filtrate, save_as_json, save_as_parquet,
    mean, std, is_win, convert_to_sft, convert_to_grpo,
)


def load_best_trail(mcts_nodes):
    node = mcts_nodes[1]
    if node["score"] == 0:
        return None

    result = [node]
    while not node["terminal"] and node["children_ids"]:
        best_child_id = max(node["children_ids"], key=lambda x: mcts_nodes[x]["score"])
        node = mcts_nodes[best_child_id]
        result.append(node)

    return result


def build_tree(nodes):
    tree = {}
    for node in nodes:
        tree[node['id']] = node
    return tree


def filter_success_paths(trails):
    success_paths = []
    for trail in trails:
        if trail[-1]['terminal'] and is_win(trail[-1]):
            success_paths.append(trail)
    return success_paths


def select_trails(trails, MAX_SIZE):
    metrics = [(trail, trail[-1]["score"], -len(trail)) for trail in trails]
    metrics.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return [item[0] for item in metrics[:MAX_SIZE]]


def load_trail(trail):
    node = trail[0]
    instruction = node["ob"]
    response_pairs = []
    for node in trail[1:]:
        response_pairs.append([node["response"], node["execute_result"]])
    return instruction, response_pairs


def trajectory_prompts(trail, env_name):
    """Preserve the actual generation input, including CoAT ancestral memories."""
    instruction, response_pairs = load_trail(trail)
    prompts = generate_prompts(instruction, response_pairs, env_name, generate_all=True)
    return [
        (node.get("generation_prompt") or node.get("coat_generation_prompt") or prompt, response)
        for node, (prompt, response) in zip(trail[1:], prompts)
    ]


def format_penalty(observation):
    return -0.05 if observation in [alfworld_error_ob, webshop_error_ob, ""] else 0


def compute_expect_score(trees):
    def get_expect_score(tree, index):
        node = tree[index]
        if not node["children_ids"]:
            score = sum(node["reward"]) / len(node["reward"])
        else:
            child_scores = []
            for child_id in node["children_ids"]:
                child_scores.append(get_expect_score(tree, child_id))
            score = sum(child_scores) / len(child_scores)
        node["score"] = score
        return node["score"]

    root_id = 1
    for tree in trees:
        get_expect_score(tree, root_id)
    return trees


def compute_softmax_score(trees, temperature=1.0):
    def get_softmax_score(tree, index):
        node = tree[index]
        if not node["children_ids"]:
            score = sum(node["reward"]) / len(node["reward"])
        else:
            child_scores = []
            for child_id in node["children_ids"]:
                child_scores.append(get_softmax_score(tree, child_id))
            max_score = max(child_scores)
            exp_scores = [math.exp((s - max_score) / temperature) for s in child_scores]
            sum_exp = sum(exp_scores)
            weights = [e / sum_exp for e in exp_scores]
            score = sum(w * s for w, s in zip(weights, child_scores))
        node["score"] = score
        return node["score"]

    root_id = 1
    for tree in trees:
        get_softmax_score(tree, root_id)
    return trees


def select_grpo_data(datas, config: Config):
    if config.method.algorithm == "bmcts":
        from .bmcts_dataset import select_bmcts_data
        return select_bmcts_data(datas, config)
    if config.method.algorithm == "tree_rpo":
        from .tree_rpo_dataset import select_tree_rpo_data
        return select_tree_rpo_data(datas, config)
    env_name = config.method.env_name
    min_std = config.dataset.min_std
    min_child = config.algo.max_child
    stop_str = config.model.stop if config.model.stop is not None else ""

    data_trees = [build_tree(item["node"]) for item in datas]
    data_trees = compute_expect_score(data_trees)

    dataset = []
    total_trails = []
    trail2tree = {}

    # stats counters
    stats = {
        "total_internal_nodes": 0,  # all non-terminal nodes with >=1 child
        "pass_min_child": 0,         # nodes with >= min_child children
        "pass_min_std": 0,           # nodes with >= min_child AND std >= min_std (== before_filter)
    }

    for index, tree in enumerate(data_trees):
        path = []
        def select_node_by_std(node):
            path.append(node)
            if node['terminal'] or not node['children_ids']:
                pass
            else:
                stats["total_internal_nodes"] += 1
                reward = []
                for child_id in node['children_ids']:
                    child = tree[child_id]
                    reward.append(child["score"] + format_penalty(child["execute_result"]))
                    select_node_by_std(child)
                std_reward = std(reward)
                if len(reward) >= min_child:
                    stats["pass_min_child"] += 1
                if len(reward) >= min_child and std_reward >= min_std:
                    stats["pass_min_std"] += 1
                    trail2tree[len(total_trails)] = index
                    total_trails.append(path.copy())
            path.pop()

        select_node_by_std(tree[1])

    for index, trail in enumerate(total_trails):
        tree = data_trees[trail2tree[index]]
        instruction, response_pairs = load_trail(trail)
        # GRPO: the rollouts are children of trail[-1] (next actions), so the prompt
        # must include ALL history pairs including trail[-1]'s own action/result.
        # generate_prompts with generate_all=False excludes the last pair (treating
        # it as prediction target, which is wrong for GRPO where children are targets).
        if not response_pairs:
            prompt = generate_prompts(instruction, response_pairs, env_name, generate_all=False)[-1][0]
        else:
            # Build prompt with all response_pairs as history (including the last one),
            # then predict children's actions.
            prompt_obj = create_prompt(instruction, env_name)
            for resp, obs in response_pairs:
                prompt_obj.update(resp, obs)
            prompt = str(prompt_obj)
        children = [tree[child_id] for child_id in trail[-1]["children_ids"]]
        recorded = [child.get("generation_prompt") or child.get("coat_generation_prompt") for child in children]
        if any(recorded):
            if any(value != recorded[0] for value in recorded):
                raise ValueError("GRPO siblings must share their actual generation prompt")
            prompt = recorded[0]

        response = []
        for child in children:
            if len(child["response"]) < 2000:
                response.append(child["response"] + stop_str)
            else:
                response.append(child["response"])

        rewards = [child["score"] + format_penalty(child["execute_result"]) for child in children]
        dataset.append(
            convert_to_grpo(
                prompt=prompt,
                ground_truth=response[rewards.index(max(rewards))],
                rollout=[[key, value] for key, value in zip(response, rewards)],
            )
        )

    return dataset, stats


def select_chain_grpo_data(datas, config: Config):
    env_name = config.method.env_name
    min_child = config.algo.max_child
    stop_str = config.model.stop if config.model.stop is not None else ""

    data_trees = [build_tree(item["node"]) for item in datas]
    dataset = []
    total_trails = []

    for index, tree in enumerate(data_trees):
        path = []
        root_node = tree[1]
        for children_id in root_node["children_ids"]:
            child_node = tree[children_id]
            tmp = [root_node, child_node]
            while child_node["children_ids"]:
                child_node = tree[child_node["children_ids"][0]]
                tmp.append(child_node)
            path.append(tmp)
        total_trails.append(path)

    for trails, tree in zip(total_trails, data_trees):
        if len(trails) < min_child:
            continue

        prompt = None
        ground_truth = None
        rollout_data = []
        for trail in trails:
            instruction, response_pairs = load_trail(trail)
            prompts = trajectory_prompts(trail, env_name)
            prompts = [(input_str, response_str + stop_str) for input_str, response_str in prompts]
            reward = mean(trail[-1]["reward"])
            rollout_data.append([prompts, reward])
            if prompt is None:
                prompt = prompts[-1][0]
                ground_truth = prompts[-1][1]

        dataset.append(
            convert_to_grpo(
                prompt=prompt,
                ground_truth=ground_truth,
                rollout=rollout_data,
            )
        )

    return dataset, {"total_internal_nodes": 0, "pass_min_child": 0, "pass_min_std": 0}


def select_sft_data(datas, config: Config):
    max_trail = config.dataset.max_trail
    env_name = config.method.env_name
    stop_str = config.model.stop if config.model.stop is not None else ""

    data_trees = [build_tree(item["node"]) for item in datas]
    data_trees = compute_expect_score(data_trees)

    dataset = []
    total_trails = []

    for index, tree in enumerate(data_trees):
        trails = []
        trail = []
        def dfs_tree_search(node):
            trail.append(node)
            if node['terminal'] or not node['children_ids']:
                trails.append(trail.copy())
            else:
                for child_id in node['children_ids']:
                    dfs_tree_search(tree[child_id])
            trail.pop()

        dfs_tree_search(tree[1])
        success_paths = filter_success_paths(trails)
        trails = select_trails(success_paths, max_trail)
        total_trails.extend(trails)

    for trail in total_trails:
        instruction, response_pairs = load_trail(trail)
        prompts = trajectory_prompts(trail, env_name)
        prompts = [(input_str, response_str + stop_str) for input_str, response_str in prompts]
        alpaca_data = convert_to_sft(prompts, system=None)
        dataset.extend(alpaca_data)

    return dataset, {"total_internal_nodes": 0, "pass_min_child": 0, "pass_min_std": 0}


def build_dataset(datas, config: Config):
    build_method = config.dataset.build_method

    if build_method == "grpo":
        dataset, stats = select_grpo_data(datas, config)
    elif build_method == "chain_grpo":
        dataset, stats = select_chain_grpo_data(datas, config)
    elif build_method == "sft":
        dataset, stats = select_sft_data(datas, config)
    else:
        raise Exception(f"Invalid dataset type: {build_method}")

    return dataset, stats


def main(override_config: dict, save_path: str, use_swanlab: bool = True):
    default_cfg = OmegaConf.structured(Config)
    override_cfg = OmegaConf.create(override_config)
    merged_config = OmegaConf.merge(default_cfg, override_cfg)
    OmegaConf.resolve(merged_config)
    config: Config = OmegaConf.to_object(merged_config)

    monitor = None
    if use_swanlab:
        try:
            from .swanlab_monitor import DatasetBuildMonitor
            monitor = DatasetBuildMonitor(
                config=config,
                raw_data_path=config.method.save_path,
                save_path=save_path,
                project_name="bgts-dataset-build",
            )
        except Exception as e:
            print(f"[build_dataset] Failed to initialize SwanLab monitor: {e}")
            monitor = None

    raw_data = load_data(config.method.save_path)
    raw_data_count = len(raw_data)

    if config.env.env_num and config.env.env_num > 0:
        raw_data = raw_data[:config.env.env_num]

    dataset, stats = build_dataset(raw_data, config)
    before_filter_count = len(dataset)
    random.shuffle(dataset)
    dataset = filtrate(dataset)
    after_filter_count = len(dataset)

    filtered_count = before_filter_count - after_filter_count
    total_internal = stats["total_internal_nodes"]
    pass_min_child = stats["pass_min_child"]
    pass_min_std = stats["pass_min_std"]
    filter_label = "min_range" if config.method.algorithm == "tree_rpo" else "min_std"
    print(
        f"dataset length: {after_filter_count} "
        f"(raw trees: {raw_data_count}, "
        f"internal nodes: {total_internal}, "
        f"pass min_child(>={config.algo.max_child}): {pass_min_child}, "
        f"before filter(pass {filter_label}): {pass_min_std}, "
        f"filtered(dedup): {filtered_count})"
    )

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    if config.dataset.build_method == "sft":
        save_as_json(dataset, save_path)
    else:
        save_as_parquet(dataset, save_path)

    if monitor is not None:
        monitor.log_build_result(
            raw_data_count=raw_data_count,
            dataset_count=after_filter_count,
            filtered_count=before_filter_count - after_filter_count,
        )
        monitor.finish(dataset_count=after_filter_count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Build dataset based on configuration file.")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the configuration file (yaml or json).")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the output dataset file.")
    parser.add_argument("--input_path", type=str, help="Tree-search JSON/JSONL input. Overrides method.save_path in the config file.")
    parser.add_argument("--env_name", choices=("alfworld", "webshop"), help="Prompt/environment type. Overrides method.env_name in the config file.")
    parser.add_argument("--no_swanlab", action="store_true", help="Disable SwanLab logging.")

    args = parser.parse_args()

    if not os.path.exists(args.config_path):
        raise FileNotFoundError(f"Configuration file not found: {args.config_path}")

    loaded_cfg = OmegaConf.load(args.config_path)
    override_config = OmegaConf.to_container(loaded_cfg, resolve=False)

    if args.input_path:
        override_config["method"]["save_path"] = args.input_path
    if args.env_name:
        override_config["method"]["env_name"] = args.env_name

    main(override_config, args.save_path, use_swanlab=not args.no_swanlab)
