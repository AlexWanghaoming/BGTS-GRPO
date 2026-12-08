"""Generate auditable repeated-goal WebShop sessions for a small catalog."""

import argparse
import json
from pathlib import Path


def build_manifest(tree_count: int, goal_count: int) -> dict:
    if tree_count <= 0 or goal_count <= 0:
        raise ValueError("tree_count and goal_count must be positive")
    tasks = []
    for index in range(tree_count):
        repeat, goal = divmod(index, goal_count)
        # WebShop recognizes 'fixed' and extracts the goal from the final field.
        tasks.append({
            "tree_index": index,
            "goal_index": goal,
            "repeat_index": repeat,
            "session_id": f"coat_r{repeat}_fixed_{goal}",
        })
    return {"catalog": "small", "tree_count": tree_count,
            "distinct_goal_count": min(tree_count, goal_count),
            "available_goal_count": goal_count, "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-count", type=int, default=1000)
    parser.add_argument("--goal-count", type=int, required=True,
                        help="Actual goal count from the loaded small catalog, not product count")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(args.tree_count, args.goal_count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("webshop-task-manifest.json", "webshop-env-paths.json"):
        if (args.output_dir / filename).exists():
            raise FileExistsError(f"Refusing to overwrite existing task mapping: {filename}")
    (args.output_dir / "webshop-task-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "webshop-env-paths.json").write_text(
        json.dumps([task["session_id"] for task in manifest["tasks"]]) + "\n", encoding="utf-8")
    print(f"Created {args.tree_count} sessions across {manifest['distinct_goal_count']} goals")


if __name__ == "__main__":
    main()
