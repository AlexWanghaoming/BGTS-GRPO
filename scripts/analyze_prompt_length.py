"""Analyze GRPO prompt length distribution from tree JSONL files.

Also diagnoses the off-by-one bug where the last history step is missing
from the training prompt.
"""
import json
import sys
import os
import math
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bgts.core_algos.util import (
    generate_prompts, std, mean,
)
from bgts.env_alfworld.prompt import alfworld_error_ob
from bgts.env_webshop.prompt import webshop_error_ob


ERROR_OBS = {alfworld_error_ob, webshop_error_ob, ""}


def format_penalty(observation):
    return -0.05 if observation in ERROR_OBS else 0


def build_tree(nodes):
    return {node["id"]: node for node in nodes}


def compute_expect_score(tree):
    def get_score(tree, index):
        node = tree[index]
        if not node["children_ids"]:
            score = sum(node["reward"]) / len(node["reward"]) if node["reward"] else 0
        else:
            child_scores = [get_score(tree, cid) for cid in node["children_ids"]]
            score = sum(child_scores) / len(child_scores)
        node["score"] = score
        return score
    get_score(tree, 1)
    return tree


def count_history_turns(prompt_str):
    """Count how many action-result turns are in the prompt.
    AlfWorld prompts have format: task \\n action1 \\n result1 \\n action2 \\n result2 \\n ...
    We count lines that start with '>' (actions).
    """
    lines = prompt_str.strip().split("\n")
    action_lines = [l for l in lines if l.strip().startswith(">")]
    return len(action_lines)


def analyze_file(filepath, min_std=0.0, min_child=4):
    with open(filepath, "r") as f:
        datas = [json.loads(line) for line in f]

    depths = []
    prompt_lengths = []
    history_turns = []
    correct_history_turns = []
    bug_examples = []

    for item in datas:
        nodes = item["node"]
        tree = build_tree(nodes)
        tree = compute_expect_score(tree)

        # Replicate select_grpo_data DFS to find decision points
        path = []

        def dfs(node):
            path.append(node)
            if node["terminal"] or not node["children_ids"]:
                pass
            else:
                rewards = []
                for cid in node["children_ids"]:
                    child = tree[cid]
                    rewards.append(child["score"] + format_penalty(child.get("execute_result", "")))
                    dfs(child)
                std_r = std(rewards) if len(rewards) > 1 else 0
                if len(rewards) >= min_child and std_r >= min_std:
                    # This is a GRPO decision point
                    decision_depth = node["depth"]
                    depths.append(decision_depth)

                    # Reconstruct response_pairs as load_trail does
                    trail = path.copy()
                    response_pairs = []
                    for n in trail[1:]:
                        response_pairs.append((n["response"], n.get("execute_result") or ""))

                    instruction = trail[0]["ob"]
                    results = generate_prompts(
                        instruction, response_pairs, "alfworld", generate_all=False
                    )
                    prompt = results[-1][0]
                    prompt_lengths.append(len(prompt))
                    turns = count_history_turns(prompt)
                    history_turns.append(turns)

                    # What the correct prompt SHOULD have (all response_pairs as history):
                    correct_turns = len(response_pairs)
                    correct_history_turns.append(correct_turns)

                    if turns < correct_turns and len(bug_examples) < 3:
                        bug_examples.append({
                            "depth": decision_depth,
                            "trail_len": len(trail),
                            "response_pairs": len(response_pairs),
                            "actual_turns_in_prompt": turns,
                            "expected_turns": correct_turns,
                            "prompt_tail": prompt[-300:] if len(prompt) > 300 else prompt,
                        })
            path.pop()

        dfs(tree[1])

    return {
        "total_tasks": len(datas),
        "grpo_samples": len(depths),
        "depth_dist": Counter(depths),
        "avg_depth": mean(depths) if depths else 0,
        "avg_prompt_len": mean(prompt_lengths) if prompt_lengths else 0,
        "avg_history_turns": mean(history_turns) if history_turns else 0,
        "avg_correct_history_turns": mean(correct_history_turns) if correct_history_turns else 0,
        "history_turns_dist": Counter(history_turns),
        "correct_history_turns_dist": Counter(correct_history_turns),
        "bug_examples": bug_examples,
    }


def main():
    import glob
    data_dir = "datas"
    if not os.path.isdir(data_dir):
        print(f"Data dir {data_dir} not found, checking server paths...")
        data_dir = "datas"

    patterns = sys.argv[1:] if len(sys.argv) > 1 else [
        "alfworld-*-train-*1000tasks*.jsonl",
    ]

    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(data_dir, pat)))

    if not files:
        print("No matching files found. Usage: python scripts/analyze_prompt_length.py [glob_patterns]")
        print(f"Searched in: {data_dir}")
        return

    files.sort()
    print(f"Found {len(files)} files\n")

    for fp in files:
        fname = os.path.basename(fp)
        algo = fname.split("-")[1] if "-" in fname else fname
        print(f"=== {algo} ===")
        print(f"File: {fname}")
        try:
            stats = analyze_file(fp)
        except Exception as e:
            print(f"  Error: {e}")
            continue
        print(f"  Total tasks: {stats['total_tasks']}")
        print(f"  GRPO samples: {stats['grpo_samples']}")
        print(f"  Avg tree depth of decision points: {stats['avg_depth']:.2f}")
        print(f"  Depth distribution: {dict(stats['depth_dist'])}")
        print(f"  Avg prompt length (chars): {stats['avg_prompt_len']:.0f}")
        print(f"  Avg history turns IN PROMPT: {stats['avg_history_turns']:.2f}")
        print(f"  Avg EXPECTED history turns:   {stats['avg_correct_history_turns']:.2f}")
        print(f"  History turns distribution (actual):   {dict(stats['history_turns_dist'])}")
        print(f"  History turns distribution (expected): {dict(stats['correct_history_turns_dist'])}")
        if stats["bug_examples"]:
            print(f"\n  ⚠️  OFF-BY-ONE BUG examples (prompt missing last history step):")
            for ex in stats["bug_examples"]:
                print(f"    depth={ex['depth']}, response_pairs={ex['response_pairs']}, "
                      f"actual_turns={ex['actual_turns_in_prompt']}, expected={ex['expected_turns']}")
        print()


if __name__ == "__main__":
    main()
