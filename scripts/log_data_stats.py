"""
Log training dataset statistics to SwanLab before training starts.
Usage: python scripts/log_data_stats.py --train_path <train.parquet> [--test_path <test.parquet>] [--tree_path <tree.jsonl>] [--algo <name>] [--project <project_name>]
"""
import argparse
import json
import os
import sys
import math
from collections import Counter

import pandas as pd


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def analyze_parquet(train_path, test_path=None, tree_path=None, algo_name=""):
    df_train = pd.read_parquet(train_path)
    n_prompts = len(df_train)

    rollout_counts = []
    reward_lists = []
    all_rewards = []
    max_rewards = []
    min_rewards = []
    best_rewards = []
    n_positive = 0
    n_all_zero = 0
    response_lens = []

    for _, row in df_train.iterrows():
        rollouts = json.loads(row['rollout']) if isinstance(row['rollout'], str) else row['rollout']
        rollout_counts.append(len(rollouts))
        rewards = [r[1] for r in rollouts]
        reward_lists.append(rewards)
        all_rewards.extend(rewards)
        max_r = max(rewards)
        min_r = min(rewards)
        max_rewards.append(max_r)
        min_rewards.append(min_r)
        best_rewards.append(max_r)
        if max_r > 0:
            n_positive += 1
        if max_r == 0:
            n_all_zero += 1
        # approximate response length
        for r in rollouts:
            response_lens.append(len(r[0]))

    # Reward distribution
    reward_dist = Counter()
    for r in all_rewards:
        bucket = round(r, 1)
        reward_dist[bucket] += 1

    # Advantage signal: how many prompts have meaningful reward variance
    high_var = sum(1 for rl in reward_lists if std(rl) >= 0.1)
    low_var = n_prompts - high_var

    stats = {
        "algo": algo_name or "unknown",
        "n_prompts": n_prompts,
        "n_rollouts_total": len(all_rewards),
        "avg_rollouts_per_prompt": mean(rollout_counts) if rollout_counts else 0,
        "min_rollouts_per_prompt": min(rollout_counts) if rollout_counts else 0,
        "max_rollouts_per_prompt": max(rollout_counts) if rollout_counts else 0,
        "prompts_with_positive_reward": n_positive,
        "prompts_with_positive_reward_pct": n_positive / n_prompts * 100 if n_prompts else 0,
        "prompts_all_zero_reward": n_all_zero,
        "mean_best_reward": mean(best_rewards),
        "mean_max_reward": mean(max_rewards),
        "mean_min_reward": mean(min_rewards),
        "mean_reward_overall": mean(all_rewards),
        "reward_std_overall": std(all_rewards),
        "mean_reward_std_within_prompt": mean([std(rl) for rl in reward_lists]),
        "prompts_with_high_variance_std_ge_0.1": high_var,
        "prompts_with_low_variance_std_lt_0.1": low_var,
        "avg_response_length": mean(response_lens) if response_lens else 0,
        "max_response_length": max(response_lens) if response_lens else 0,
    }

    if test_path and os.path.exists(test_path):
        df_test = pd.read_parquet(test_path)
        stats["n_test_prompts"] = len(df_test)
    else:
        stats["n_test_prompts"] = 0

    # If tree_path is provided, also analyze tree-level stats
    tree_stats = {}
    if tree_path and os.path.exists(tree_path):
        tree_stats = analyze_tree(tree_path)
        stats.update(tree_stats)

    return stats


def analyze_tree(tree_path):
    """Analyze the raw tree JSONL to get success rate and sample distribution per task."""
    from bgts.env_alfworld import alfworld_error_ob
    from bgts.env_webshop import webshop_error_ob

    def format_penalty(ob):
        return -0.05 if ob in [alfworld_error_ob, webshop_error_ob, ""] else 0

    total_tasks = 0
    total_nodes = 0
    success_tasks = 0
    tasks_with_grpo_data = 0
    samples_per_task = []
    nodes_per_task = []
    depth_per_task = []

    with open(tree_path) as f:
        for line in f:
            total_tasks += 1
            item = json.loads(line)
            nodes_list = item['node']
            tree = {n['id']: n for n in nodes_list}
            total_nodes += len(nodes_list)
            nodes_per_task.append(len(nodes_list))

            max_d = max(n.get('depth', 0) for n in nodes_list)
            depth_per_task.append(max_d)

            def get_expect(idx):
                node = tree[idx]
                if not node['children_ids']:
                    node['score'] = mean(node.get('reward', [0]))
                else:
                    child_scores = [get_expect(cid) for cid in node['children_ids']]
                    node['score'] = mean(child_scores)
                return node['score']
            get_expect(1)

            has_success = any(
                n.get('terminal', False) and n.get('score', 0) >= 1.0
                for n in nodes_list
            )
            if has_success:
                success_tasks += 1

            n_samples = 0
            def dfs(idx):
                nonlocal n_samples
                node = tree[idx]
                if node.get('terminal', False) or not node['children_ids']:
                    return
                rewards = [tree[cid]['score'] + format_penalty(tree[cid].get('execute_result', ''))
                           for cid in node['children_ids']]
                if len(node['children_ids']) >= 4:
                    s = std(rewards)
                    if s >= 0.1:
                        n_samples += 1
                for cid in node['children_ids']:
                    dfs(cid)
            dfs(1)
            samples_per_task.append(n_samples)
            if n_samples > 0:
                tasks_with_grpo_data += 1

    dist = Counter(samples_per_task)
    return {
        "tree_total_tasks": total_tasks,
        "tree_total_nodes": total_nodes,
        "tree_avg_nodes_per_task": mean(nodes_per_task),
        "tree_avg_depth": mean(depth_per_task),
        "tree_success_tasks": success_tasks,
        "tree_success_rate": success_tasks / total_tasks * 100 if total_tasks else 0,
        "tree_tasks_with_grpo_data": tasks_with_grpo_data,
        "tree_avg_samples_per_task": mean(samples_per_task),
        "tree_total_grpo_samples_before_filter": sum(samples_per_task),
        "tree_max_samples_in_one_task": max(samples_per_task) if samples_per_task else 0,
        "tree_samples_distribution": dict(sorted(dist.items())),
    }


def log_to_swanlab(stats, project_name, run_name=None):
    """Log stats to SwanLab."""
    try:
        import swanlab
    except ImportError:
        print("[WARN] swanlab not installed, skipping SwanLab logging")
        return None

    # Convert non-scalar values to strings for logging
    scalar_stats = {}
    config = {}
    for k, v in stats.items():
        if isinstance(v, (int, float)):
            scalar_stats[k] = v
        elif isinstance(v, dict):
            config[k] = json.dumps(v, ensure_ascii=False)
        else:
            config[k] = str(v)

    swanlab_dir = os.getenv("SWANLAB_DIR", "swanlab_log")
    run = swanlab.init(
        project=project_name,
        experiment_name=run_name or f"dataset-stats-{stats.get('algo', 'unknown')}",
        config=config,
        logdir=swanlab_dir,
    )

    # Log as a single step with all metrics
    swanlab.log(scalar_stats, step=0)

    # Print summary table
    print("\n" + "=" * 60)
    print(" Training Dataset Statistics (logged to SwanLab)")
    print("=" * 60)
    print(f"  Algorithm           : {stats.get('algo', 'N/A')}")
    print(f"  Prompts (train)     : {stats['n_prompts']}")
    print(f"  Prompts (test)      : {stats.get('n_test_prompts', 0)}")
    print(f"  Total rollouts      : {stats['n_rollouts_total']}")
    print(f"  Rollouts/prompt     : {stats['avg_rollouts_per_prompt']:.1f} (avg), "
          f"{stats['min_rollouts_per_prompt']}-{stats['max_rollouts_per_prompt']} (range)")
    print(f"  Prompts w/ reward>0 : {stats['prompts_with_positive_reward']} "
          f"({stats['prompts_with_positive_reward_pct']:.1f}%)")
    print(f"  Mean best reward    : {stats['mean_best_reward']:.3f}")
    print(f"  Mean reward (all)   : {stats['mean_reward_overall']:.3f}")
    print(f"  Reward std (overall): {stats['reward_std_overall']:.3f}")
    print(f"  Mean std/prompt     : {stats['mean_reward_std_within_prompt']:.3f}")
    print(f"  High-variance prompts (std>=0.1): {stats['prompts_with_high_variance_std_ge_0.1']}")
    print(f"  Low-variance prompts  (std<0.1) : {stats['prompts_with_low_variance_std_lt_0.1']}")
    print(f"  Avg response length : {stats['avg_response_length']:.0f} chars")

    if 'tree_total_tasks' in stats:
        print(f"\n  --- Raw Tree Statistics ---")
        print(f"  Total tasks (searched)    : {stats['tree_total_tasks']}")
        print(f"  Success tasks (reward=1)  : {stats['tree_success_tasks']} "
              f"({stats['tree_success_rate']:.1f}%)")
        print(f"  Tasks producing GRPO data : {stats['tree_tasks_with_grpo_data']}")
        print(f"  Avg nodes/task            : {stats['tree_avg_nodes_per_task']:.1f}")
        print(f"  Avg tree depth            : {stats['tree_avg_depth']:.1f}")
        print(f"  Total GRPO samples (pre-filter): {stats['tree_total_grpo_samples_before_filter']}")
        print(f"  Samples/task distribution : {stats['tree_samples_distribution']}")
        data_yield = stats['n_prompts'] / stats['tree_total_tasks'] * 100 if stats['tree_total_tasks'] else 0
        print(f"  Data yield (prompts/tasks): {data_yield:.1f}%")

    print("=" * 60)
    swanlab_url = "N/A"
    try:
        if hasattr(swanlab, "get_url"):
            swanlab_url = swanlab.get_url()
    except Exception:
        pass
    print(f"  SwanLab URL: {swanlab_url}")
    print("=" * 60 + "\n")

    return run


def main():
    parser = argparse.ArgumentParser(description="Log dataset stats to SwanLab before training.")
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, default=None)
    parser.add_argument("--tree_path", type=str, default=None)
    parser.add_argument("--algo", type=str, default="")
    parser.add_argument("--project", type=str, default="bgts-offline-grpo")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--no_swanlab", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.train_path):
        print(f"ERROR: train file not found: {args.train_path}", file=sys.stderr)
        sys.exit(1)

    # Infer algo name from path if not provided
    algo = args.algo
    if not algo:
        basename = os.path.basename(args.train_path)
        for a in ["mcts", "complete_mcts", "beam_search", "two_level_beam",
                   "best_first_tree_search", "self_eval_beam"]:
            if a in basename:
                algo = a
                break

    stats = analyze_parquet(args.train_path, args.test_path, args.tree_path, algo)

    if args.no_swanlab:
        # Just print, don't log to swanlab
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return stats

    run = log_to_swanlab(stats, args.project, args.run_name)
    return stats


if __name__ == "__main__":
    main()
