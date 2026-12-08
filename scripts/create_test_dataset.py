#!/usr/bin/env python3
"""Create evaluation datasets (parquet) for ALFWorld and WebShop testing.

The dataset contains env_path entries for online interaction during validation.
Usage:
    # For ALFWorld (requires ALFWORLD_API_URL running):
    python scripts/create_test_dataset.py --benchmark alfworld --output ./dataset/alfworld/test_eval.parquet

    # For WebShop:
    python scripts/create_test_dataset.py --benchmark webshop --output ./dataset/webshop/test_eval.parquet --env-num 500
"""

import argparse
import json
import os
import sys

import pandas as pd


def get_alfworld_test_paths(env_num=None):
    """Fetch ALFWorld test environment paths from the running API."""
    import requests
    base_url = os.environ.get("ALFWORLD_API_URL", "http://127.0.0.1:36001").rstrip("/")
    try:
        resp = requests.get(f"{base_url}/env_path", params={"env_split": "test"}, timeout=30)
        resp.raise_for_status()
        env_paths = resp.json()
    except Exception as e:
        raise RuntimeError(
            f"Failed to fetch ALFWorld test env paths from {base_url}. "
            f"Make sure ALFWorld API is running. Error: {e}"
        )
    if env_num is not None and env_num > 0:
        env_paths = env_paths[:env_num]
    print(f"ALFWorld: loaded {len(env_paths)} test environments")
    return env_paths


def get_webshop_test_paths(env_num=None):
    """Generate WebShop test environment paths (fixed_0 to fixed_N-1)."""
    if env_num is None or env_num <= 0:
        env_num = 500
    env_num = min(env_num, 500)
    env_paths = [f"fixed_{idx}" for idx in range(0, env_num)]
    print(f"WebShop: generated {len(env_paths)} test environments (fixed_0 to fixed_{env_num - 1})")
    return env_paths


def create_eval_dataset(env_paths, output_path):
    """Create a parquet dataset with env_path for online evaluation."""
    # Dummy rollout format: json.dumps of [[response_text, reward], ...]
    # Type of [0][0] must be str to match rollout_data_type == str branch
    dummy_rollout = json.dumps([["placeholder_action <", 0.0]])

    records = []
    for i, env_path in enumerate(env_paths):
        records.append({
            "problem": f"eval task {i}",
            "ground_truth": "placeholder",
            "rollout": dummy_rollout,
            "env_path": env_path,
        })

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(records)} eval samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Create evaluation parquet for testing.")
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["alfworld", "webshop"],
        help="Which benchmark to create dataset for.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output parquet file path.",
    )
    parser.add_argument(
        "--env-num",
        type=int,
        default=None,
        help="Number of test environments to include. Default: all (134 for alfworld, 500 for webshop).",
    )
    args = parser.parse_args()

    if args.benchmark == "alfworld":
        env_paths = get_alfworld_test_paths(args.env_num)
    else:
        env_paths = get_webshop_test_paths(args.env_num)

    create_eval_dataset(env_paths, args.output)


if __name__ == "__main__":
    main()
