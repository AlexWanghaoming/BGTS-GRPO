#!/usr/bin/env python3
"""Analyze evaluation results: per-task-type breakdown for ALFWorld, score/success for WebShop.

Usage:
    python scripts/analyze_eval_results.py --benchmark alfworld --results-dir ./saves/exp/results
    python scripts/analyze_eval_results.py --benchmark webshop --results-dir ./saves/exp/results
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict


# ALFWorld task type mapping: check these SUBSTRINGS in the env_path.
# Order matters: more specific patterns first (pick_two before pick, pick_X_then_place before pick_and_place).
ALFWORLD_TYPE_MAP = [
    ("pick_two_obj", "Pick2"),
    ("pick_clean_then_place", "Clean"),
    ("pick_heat_then_place", "Heat"),
    ("pick_cool_then_place", "Cool"),
    ("look_at_obj", "Look"),
    ("pick_and_place", "Pick"),
]

# Order for display
ALFWORLD_DISPLAY_ORDER = ["Pick", "Clean", "Heat", "Cool", "Look", "Pick2", "avg"]


def classify_alfworld_type(env_path: str) -> str:
    """Classify ALFWorld env_path into task type (Pick, Clean, Heat, Cool, Look, Pick2).

    Path examples:
      .../json_2.1.1/valid_unseen/pick_and_place_something-xxx/trial_xxx/game.tw-pddl
      .../json_2.1.1/train/pick_clean_then_place_in_xxx-xxx/trial_xxx/game.tw-pddl
      .../json_2.1.1/valid_seen/look_at_obj_in_light-xxx/trial_xxx/game.tw-pddl
    Uses substring matching (same approach as bgts/env_alfworld/environment.py get_type)
    so it is robust to directory depth changes.
    """
    for keyword, display_name in ALFWORLD_TYPE_MAP:
        if keyword in env_path:
            return display_name
    return "other"


def load_results(results_dir: str) -> list[dict]:
    """Load per-env results from all rank JSONL files."""
    pattern = os.path.join(results_dir, "rank*_env_results.jsonl")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"ERROR: No result files found matching {pattern}", file=sys.stderr)
        sys.exit(1)

    results = []
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                results.append(json.loads(line))
    return results


def analyze_alfworld(results: list[dict]) -> dict:
    """Compute per-type success rates for ALFWorld."""
    type_stats = defaultdict(lambda: {"total": 0, "success": 0, "rewards": []})
    errors = []

    for item in results:
        env_path = item["env_path"]
        reward = float(item["reward"])
        if item.get("error"):
            errors.append({"env_path": env_path, "error": item["error"]})

        task_type = classify_alfworld_type(env_path)
        type_stats[task_type]["total"] += 1
        type_stats[task_type]["rewards"].append(reward)
        if reward > 0:  # ALFWorld: reward=1 means success
            type_stats[task_type]["success"] += 1

    # Compute overall
    all_rewards = [r for s in type_stats.values() for r in s["rewards"]]
    total = sum(s["total"] for s in type_stats.values())
    total_success = sum(s["success"] for s in type_stats.values())

    output_lines = []
    output_lines.append("=" * 60)
    output_lines.append("ALFWorld Evaluation Results")
    output_lines.append("=" * 60)
    output_lines.append(f"{'Type':<10} {'Success':>8} {'Total':>8} {'Rate':>8}")
    output_lines.append("-" * 40)

    for type_name in ALFWORLD_DISPLAY_ORDER:
        if type_name == "avg":
            continue
        stats = type_stats.get(type_name, {"total": 0, "success": 0, "rewards": []})
        t = stats["total"]
        s = stats["success"]
        rate = s / t * 100 if t > 0 else 0.0
        output_lines.append(f"{type_name:<10} {s:>8} {t:>8} {rate:>7.1f}%")

    # Other/unknown types
    for type_name, stats in type_stats.items():
        if type_name not in ALFWORLD_DISPLAY_ORDER:
            t = stats["total"]
            s = stats["success"]
            rate = s / t * 100 if t > 0 else 0.0
            output_lines.append(f"{type_name:<10} {s:>8} {t:>8} {rate:>7.1f}%")

    output_lines.append("-" * 40)
    avg_rate = total_success / total * 100 if total > 0 else 0.0
    output_lines.append(f"{'avg':<10} {total_success:>8} {total:>8} {avg_rate:>7.1f}%")
    output_lines.append("")

    if errors:
        output_lines.append(f"Errors: {len(errors)} environments failed")
        for e in errors[:5]:
            output_lines.append(f"  {e['env_path']}: {e['error']}")
        if len(errors) > 5:
            output_lines.append(f"  ... and {len(errors) - 5} more")
        output_lines.append("")

    summary = {
        "per_type": {},
        "avg_success_rate": avg_rate,
        "total": total,
        "total_success": total_success,
        "errors": len(errors),
    }
    for type_name in ALFWORLD_DISPLAY_ORDER:
        if type_name == "avg":
            continue
        stats = type_stats.get(type_name, {"total": 0, "success": 0})
        t = stats["total"]
        s = stats["success"]
        summary["per_type"][type_name] = {
            "success": s,
            "total": t,
            "rate": s / t * 100 if t > 0 else 0.0,
        }

    return {"lines": output_lines, "summary": summary}


def analyze_webshop(results: list[dict]) -> dict:
    """Compute average score and success rate for WebShop."""
    rewards = []
    errors = []
    success_threshold = 1.0  # WebShop: reward >= 1.0 means successfully purchased correct item

    for item in results:
        reward = float(item["reward"])
        if item.get("error"):
            errors.append({"env_path": item["env_path"], "error": item["error"]})
        rewards.append(reward)

    total = len(rewards)
    if total == 0:
        return {"lines": ["No results found."], "summary": {}}

    avg_score = sum(rewards) / total
    success_count = sum(1 for r in rewards if r >= success_threshold)
    success_rate = success_count / total * 100

    # Score distribution
    bins = {"0.0": 0, "0.0-0.5": 0, "0.5-0.99": 0, "1.0": 0}
    for r in rewards:
        if r == 0.0:
            bins["0.0"] += 1
        elif r < 0.5:
            bins["0.0-0.5"] += 1
        elif r < 1.0:
            bins["0.5-0.99"] += 1
        else:
            bins["1.0"] += 1

    output_lines = []
    output_lines.append("=" * 60)
    output_lines.append("WebShop Evaluation Results")
    output_lines.append("=" * 60)
    output_lines.append(f"Total tasks:       {total}")
    output_lines.append(f"Average score:     {avg_score:.4f}")
    output_lines.append(f"Success rate:      {success_rate:.1f}%  ({success_count}/{total})")
    output_lines.append(f"Success threshold: reward >= {success_threshold}")
    output_lines.append("")
    output_lines.append("Score distribution:")
    for label, count in bins.items():
        pct = count / total * 100 if total > 0 else 0
        bar = "█" * int(pct / 2)
        output_lines.append(f"  {label:<10} {count:>4} ({pct:5.1f}%) {bar}")
    output_lines.append("")

    if errors:
        output_lines.append(f"Errors: {len(errors)} environments failed")
        for e in errors[:5]:
            output_lines.append(f"  {e['env_path']}: {e['error']}")
        if len(errors) > 5:
            output_lines.append(f"  ... and {len(errors) - 5} more")
        output_lines.append("")

    summary = {
        "total": total,
        "avg_score": avg_score,
        "success_count": success_count,
        "success_rate": success_rate,
        "errors": len(errors),
    }

    return {"lines": output_lines, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description="Analyze BGTS evaluation results.")
    parser.add_argument("--benchmark", required=True, choices=["alfworld", "webshop"])
    parser.add_argument("--results-dir", required=True, help="Directory containing rank*_env_results.jsonl files")
    parser.add_argument("--output", default=None, help="Output file for results (default: <results_dir>/analysis.txt)")
    args = parser.parse_args()

    results = load_results(args.results_dir)
    print(f"Loaded {len(results)} environment results from {args.results_dir}")

    if args.benchmark == "alfworld":
        analysis = analyze_alfworld(results)
    else:
        analysis = analyze_webshop(results)

    text = "\n".join(analysis["lines"])
    print(text)

    output_path = args.output or os.path.join(args.results_dir, "analysis.txt")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"Results saved to: {output_path}")

    # Also save summary as JSON
    summary_path = os.path.join(args.results_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(analysis["summary"], f, indent=2, ensure_ascii=False)
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
