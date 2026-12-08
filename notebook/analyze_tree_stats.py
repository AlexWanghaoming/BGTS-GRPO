#!/usr/bin/env python3
"""
诊断脚本：分析BeamSearch生成的树数据统计信息
用法：python analyze_tree_stats.py <tree_jsonl_path>
"""

import json
import sys
from collections import Counter
import numpy as np


def build_tree(nodes):
    tree = {}
    for node in nodes:
        tree[node['id']] = node
    return tree


def compute_expect_score(tree):
    """递归计算期望score（和build_dataset.py一致）"""
    def get_expect_score(index):
        node = tree[index]
        if not node["children_ids"]:
            score = sum(node["reward"]) / len(node["reward"]) if node["reward"] else 0
        else:
            child_scores = []
            for child_id in node["children_ids"]:
                child_scores.append(get_expect_score(child_id))
            score = sum(child_scores) / len(child_scores)
        node["score"] = score
        return node["score"]
    get_expect_score(1)


ALFWORLD_ERROR_OB = "Nothing happens."
WEBSHOP_ERROR_OB = "Invalid action!"

def format_penalty(observation):
    """和build_dataset.py一致 -0.05 for error/empty"""
    return -0.05 if observation in [ALFWORLD_ERROR_OB, WEBSHOP_ERROR_OB, "", None] else 0


def analyze_tree_file(filepath):
    n_trees = 0
    n_error = 0

    # 统计量
    rollout_counts = []
    max_depths = []
    total_nodes_per_tree = []
    branch_nodes_per_tree = []
    grpo_selected_per_tree = []
    all_branch_depths = Counter()
    all_grpo_depths = Counter()
    all_stds = []
    grpo_stds = []
    child_count_dist = Counter()
    prompt_length_estimates = []

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tree_dict = json.loads(line)
            if tree_dict.get("_error") is not None:
                n_error += 1
                continue

            nodes = tree_dict.get("node", [])
            if not nodes:
                continue

            tree = build_tree(nodes)
            compute_expect_score(tree)
            n_trees += 1

            root = tree[1]
            n_rollouts = len(root.get("reward", []))
            rollout_counts.append(n_rollouts)

            # 统计所有节点
            max_depth = 0
            n_branch = 0
            n_grpo = 0
            n_total = 0

            for node_id, node in tree.items():
                n_total += 1
                depth = node.get("depth", 0)
                max_depth = max(max_depth, depth)

                children_ids = node.get("children_ids", [])
                n_children = len(children_ids)
                child_count_dist[n_children] += 1

                # 分支点（>=4个children，即max_child个扩展）
                if n_children >= 4:
                    n_branch += 1
                    all_branch_depths[depth] += 1

                    # 计算子节点reward std（和select_grpo_data一致）
                    rewards = []
                    for child_id in children_ids:
                        child = tree[child_id]
                        r = child["score"] + format_penalty(child.get("execute_result", ""))
                        rewards.append(r)
                    std_r = float(np.std(rewards)) if len(rewards) >= 2 else 0
                    all_stds.append(std_r)

                    # 是否通过GRPO筛选 (std >= 0.1)
                    if std_r >= 0.1:
                        n_grpo += 1
                        all_grpo_depths[depth] += 1
                        grpo_stds.append(std_r)
                        # prompt长度估算: root到当前节点的路径长度 = depth
                        # depth=0表示root后面直接扩展(0轮历史)，depth=d表示有d轮历史
                        # 加上bug修复后多1轮，但平均差不多
                        prompt_length_estimates.append(depth)

            max_depths.append(max_depth)
            total_nodes_per_tree.append(n_total)
            branch_nodes_per_tree.append(n_branch)
            grpo_selected_per_tree.append(n_grpo)

    if n_trees == 0:
        print("No valid trees found!")
        return

    print(f"=== 树数据统计: {filepath} ===")
    print(f"总树数: {n_trees} (错误跳过: {n_error})")
    print()

    # Rollout数量
    print(f"--- Rollout/仿真数量 (实际max_simulations) ---")
    print(f"  均值: {np.mean(rollout_counts):.1f}")
    print(f"  中位数: {np.median(rollout_counts):.1f}")
    print(f"  最小: {np.min(rollout_counts)}, 最大: {np.max(rollout_counts)}")
    rc = Counter(rollout_counts)
    for k in sorted(rc.keys()):
        print(f"    {k} rollouts: {rc[k]} 棵树")
    print()

    # 最大深度
    print(f"--- 树最大深度 ---")
    print(f"  均值: {np.mean(max_depths):.1f}")
    print(f"  中位数: {np.median(max_depths):.1f}")
    print(f"  最小: {np.min(max_depths)}, 最大: {np.max(max_depths)}")
    print()

    # 总节点数
    print(f"--- 每棵树总节点数 ---")
    print(f"  均值: {np.mean(total_nodes_per_tree):.1f}")
    print(f"  中位数: {np.median(total_nodes_per_tree):.1f}")
    print()

    # 分支点
    print(f"--- 分支点 (>=4 children) ---")
    print(f"  均值: {np.mean(branch_nodes_per_tree):.1f}")
    print(f"  中位数: {np.median(branch_nodes_per_tree):.1f}")
    total_branch = sum(branch_nodes_per_tree)
    print(f"  1000树总分支点: ~{int(total_branch * 1000 / n_trees)}")
    print()

    # GRPO选中的样本
    print(f"--- GRPO选中样本 (std>=0.1, >=4 children) ---")
    print(f"  均值: {np.mean(grpo_selected_per_tree):.1f}")
    print(f"  中位数: {np.median(grpo_selected_per_tree):.1f}")
    total_grpo = sum(grpo_selected_per_tree)
    print(f"  1000树总GRPO样本: ~{int(total_grpo * 1000 / n_trees)}")
    print()

    # GRPO选中节点的深度分布
    if all_grpo_depths:
        print(f"--- GRPO样本深度分布 (深度=历史对话轮数) ---")
        total_g = sum(all_grpo_depths.values())
        for depth in sorted(all_grpo_depths.keys()):
            cnt = all_grpo_depths[depth]
            pct = 100.0 * cnt / total_g
            print(f"  深度{depth}: {cnt} ({pct:.1f}%) → prompt含{depth}轮历史")
        mean_grpo_depth = sum(d * c for d, c in all_grpo_depths.items()) / total_g
        print(f"  平均深度: {mean_grpo_depth:.1f} 轮历史")
        print()

    # Reward std
    if all_stds:
        print(f"--- 分支点子节点reward std ---")
        print(f"  所有分支点均值: {np.mean(all_stds):.3f}, 中位数: {np.median(all_stds):.3f}")
        below = sum(1 for x in all_stds if x < 0.1)
        above = sum(1 for x in all_stds if x >= 0.1)
        print(f"  std < 0.1 (被过滤): {below} ({100*below/len(all_stds):.1f}%)")
        print(f"  std >= 0.1 (保留): {above} ({100*above/len(all_stds):.1f}%)")
        if grpo_stds:
            print(f"  GRPO样本std均值: {np.mean(grpo_stds):.3f}")
        print()

    # 估算prompt长度
    if prompt_length_estimates:
        # 粗略估算：base prompt ~150 tokens, 每轮(action, result) ~80-120 tokens
        avg_turn_tokens = 100
        base_tokens = 150
        avg_history = np.mean(prompt_length_estimates)
        avg_prompt = base_tokens + avg_history * avg_turn_tokens
        print(f"--- Prompt长度估算 ---")
        print(f"  平均历史轮数: {avg_history:.1f}")
        print(f"  估算平均prompt长度: ~{avg_prompt:.0f} tokens")
        print(f"  (base={base_tokens} + 每轮~{avg_turn_tokens}tokens)")
        print()

    # 子节点数量分布
    print(f"--- 节点children数量分布 ---")
    for nc in sorted(child_count_dist.keys()):
        cnt = child_count_dist[nc]
        pct = 100.0 * cnt / sum(child_count_dist.values())
        label = "(叶子/simulate链)" if nc <= 1 else "(beam中间节点)" if nc == 2 else "(扩展分支点)" if nc >= 4 else ""
        print(f"  {nc} children: {cnt} ({pct:.1f}%) {label}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <tree_jsonl_path>")
        sys.exit(1)
    analyze_tree_file(sys.argv[1])
