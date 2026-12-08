"""Analyze false-negative pruning statistics from pruned_nodes.jsonl.

Usage:
    # from project root, with bgts on PYTHONPATH:
    python scripts/analyze_fnr.py --pruned <path/to/pruned_nodes.jsonl> [--tree <path/to/tree.jsonl>]
                                  [--success-threshold 1.0]
                                  [--group-by algorithm|step|depth|env]
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from bgts.core_algos.prune_fnr import (
    compute_shallow_fnr_from_snapshots,
    aggregate_fnr_by_step,
    aggregate_fnr_by_depth,
)


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_tree_success_set(tree_rows: list[dict]) -> set[int]:
    """Return the set of node_ids that lie on any successful root->terminal path
    in the retained tree.  A node is on a success path iff any descendant
    terminal node in the serialized tree has reward >= threshold.

    We approximate: a node is success-reachable if there exists a descendant
    terminal in the saved tree with reward >= 1.  Since pruned nodes are
    *absent* from tree.jsonl (they never appear as children), any node whose
    id appears in tree.jsonl and is an ancestor of a successful terminal is
    on a retained success path; conversely any pruned node whose parent id
    appears in the retained tree but has no successful descendant through
    the pruned node itself cannot be validated this way.

    For this script we answer a simpler question: for each pruned node, does
    the PRUNED NODE ITSELF correspond to a state that is terminal-success?
    That is exactly the shallow FNR we already compute via node_value.
    For a stronger bound we also report: of all pruned nodes, how many have
    value >= threshold (shallow), vs how many have value == 0 but their
    parent appears on a success path (the parent was kept and eventually
    succeeded via a sibling).  This "sibling-success" statistic measures
    whether pruning kept a *different* child that also succeeded.
    """
    raise NotImplementedError  # placeholder


def compute_sibling_success_fnr(pruned: list[dict], tree_rows: list[dict]) -> dict:
    """For pruned nodes whose parent is retained and leads to success via a
    sibling, count how many pruned children existed under that parent.

    This is NOT a false negative (the parent still succeeded through another
    child) but rather shows how redundant or diverse the children are.
    """
    parent_success: dict[int, bool] = {}
    for row in tree_rows:
        node_id = row.get("id")
        if node_id is None:
            continue
        children = row.get("children", [])
        if not children and any(r >= 1.0 for r in row.get("reward", [])):
            n = node_id
            while n is not None:
                parent_success[n] = True
                parent_entry = next((r for r in tree_rows if r.get("id") == n), None)
                if parent_entry is None:
                    break
                n = parent_entry.get("parent_id")
    sibling_fn = 0
    total_with_parent = 0
    for snap in pruned:
        pid = snap.get("parent_id")
        if pid is None:
            continue
        total_with_parent += 1
        if pid in parent_success and snap.get("node_value", 0) < 1.0:
            sibling_fn += 1
    return {
        "total_pruned_with_parent": total_with_parent,
        "sibling_succeeded": sibling_fn,
        "sibling_success_rate": sibling_fn / total_with_parent if total_with_parent else 0.0,
    }


def print_report(
    pruned: list[dict],
    tree_rows: Optional[list[dict]],
    success_threshold: float,
    group_by: Optional[str],
):
    if not pruned:
        print("No pruned-node snapshots found.")
        return

    overall = compute_shallow_fnr_from_snapshots(pruned, success_threshold)
    print("=" * 64)
    print(f"Overall shallow FNR  (threshold={success_threshold})")
    print("=" * 64)
    print(f"  total pruned nodes       : {overall.total_pruned}")
    print(f"  shallow false negatives  : {overall.shallow_fn}")
    print(f"  shallow FNR (lower bound): {overall.shallow_fnr:.4f}  ({overall.shallow_fnr*100:.2f}%)")
    print()

    by_algo = defaultdict(list)
    for snap in pruned:
        by_algo[snap.get("algorithm", "unknown")].append(snap)

    print("-" * 64)
    print("Shallow FNR by algorithm:")
    print("-" * 64)
    for algo, snaps in sorted(by_algo.items()):
        r = compute_shallow_fnr_from_snapshots(snaps, success_threshold)
        print(f"  {algo:25s}  pruned={r.total_pruned:6d}  "
              f"shallow_fn={r.shallow_fn:5d}  FNR={r.shallow_fnr:.4f}")
    print()

    if group_by == "step":
        print("-" * 64)
        print("Shallow FNR by search step (round of pruning):")
        print("-" * 64)
        for algo, snaps in sorted(by_algo.items()):
            print(f"  [{algo}]")
            by_step = aggregate_fnr_by_step(snaps, success_threshold)
            for step, stats in by_step.items():
                print(f"    step={step:3d}  pruned={stats['total']:5d}  "
                      f"shallow_fn={stats['shallow_fn']:4d}  "
                      f"FNR={stats['shallow_fnr']:.4f}")
        print()

    if group_by == "depth":
        print("-" * 64)
        print("Shallow FNR by node depth (distance from root):")
        print("-" * 64)
        for algo, snaps in sorted(by_algo.items()):
            print(f"  [{algo}]")
            by_depth = aggregate_fnr_by_depth(snaps, success_threshold)
            for depth, stats in by_depth.items():
                print(f"    depth={depth:3d}  pruned={stats['total']:5d}  "
                      f"shallow_fn={stats['shallow_fn']:4d}  "
                      f"FNR={stats['shallow_fnr']:.4f}")
        print()

    if group_by == "env" or tree_rows is not None:
        by_env = defaultdict(list)
        for snap in pruned:
            by_env[snap.get("env_id", "unknown")].append(snap)
        print("-" * 64)
        print(f"Per-env shallow FNR ({len(by_env)} envs):")
        print("-" * 64)
        fn_envs = 0
        for env_id, snaps in sorted(by_env.items()):
            r = compute_shallow_fnr_from_snapshots(snaps, success_threshold)
            if r.shallow_fn > 0:
                fn_envs += 1
            print(f"  {str(env_id):60s}  pruned={r.total_pruned:4d}  "
                  f"shallow_fn={r.shallow_fn:3d}  FNR={r.shallow_fnr:.4f}")
        print(f"\n  envs with >=1 shallow false negative: {fn_envs}/{len(by_env)}")
        print()

    if tree_rows:
        sib = compute_sibling_success_fnr(pruned, tree_rows)
        print("-" * 64)
        print("Sibling-success statistic (parent retained and succeeded via another child):")
        print("-" * 64)
        print(f"  pruned with retained parent  : {sib['total_pruned_with_parent']}")
        print(f"  parent succeeded via sibling : {sib['sibling_succeeded']}")
        print(f"  rate                         : {sib['sibling_success_rate']:.4f}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Analyze FNR from pruned_nodes.jsonl")
    parser.add_argument("--pruned", required=True, help="path to pruned_nodes.jsonl")
    parser.add_argument("--tree", default=None, help="optional path to tree.jsonl for richer analysis")
    parser.add_argument("--success-threshold", type=float, default=1.0)
    parser.add_argument("--group-by", choices=["algorithm", "step", "depth", "env"], default="algorithm")
    args = parser.parse_args()

    if not os.path.exists(args.pruned):
        print(f"ERROR: pruned file not found: {args.pruned}", file=sys.stderr)
        sys.exit(1)

    pruned = load_jsonl(args.pruned)
    tree_rows = None
    if args.tree:
        if not os.path.exists(args.tree):
            print(f"WARNING: tree file not found: {args.tree}", file=sys.stderr)
        else:
            tree_rows = load_jsonl(args.tree)

    print_report(pruned, tree_rows, args.success_threshold, args.group_by)


if __name__ == "__main__":
    main()
