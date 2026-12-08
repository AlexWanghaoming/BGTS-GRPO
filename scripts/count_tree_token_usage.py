#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT_FILES = [
    "alfworld-beam_search-train-1000-Qwen2.5-1.5B-Chat-sft-qwen3-max-3400-fixbug.jsonl",
    "alfworld-mcts-train-1000-Qwen2.5-1.5B-Chat-sft-qwen3-max-3400-fixbug.jsonl",
]


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _build_effective_input(
    node_id: int,
    node_map: dict[int, dict[str, Any]],
    cache: dict[int, str],
    visiting: set[int],
) -> str:
    cached = cache.get(node_id)
    if cached is not None:
        return cached

    if node_id in visiting:
        raise ValueError(f"Cycle detected in tree at node id={node_id}")
    visiting.add(node_id)

    node = node_map[node_id]
    parent_id = node.get("parent_id")
    parts: list[str] = []

    if parent_id in node_map:
        parent_input = _build_effective_input(parent_id, node_map, cache, visiting) # 递归
        if parent_input:
            parts.append(parent_input)
        parent_response = _normalize_text(node_map[parent_id].get("response"))
        if parent_response:
            parts.append(parent_response)

    node_ob = _normalize_text(node.get("ob"))
    if node_ob:
        parts.append(node_ob)

    visiting.remove(node_id)
    merged = "\n".join(parts)
    cache[node_id] = merged
    return merged


def _make_token_counter(tokenizer_name: str):
    if tokenizer_name == "whitespace":

        def _count_tokens(text: str) -> int:
            return len(text.split()) if text else 0

        return _count_tokens

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    def _count_tokens(text: str) -> int:
        if not text:
            return 0
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return _count_tokens


def process_jsonl(
    input_file: Path,
    count_tokens,
    max_lines: int | None = None,
) -> dict[str, Any]:
    trees = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_rollouts = 0

    with input_file.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if max_lines is not None and line_idx >= max_lines:
                break
            line = line.strip()
            if not line:
                continue

            payload = json.loads(line)
            trees += 1
            node_list = payload.get("node", [])
            node_map: dict[int, dict[str, Any]] = {}
            for item in node_list:
                node_id = item.get("id")
                if node_id is None:
                    continue
                node_map[node_id] = item

            cache: dict[int, str] = {}
            root_candidates = [node for node in node_map.values() if node.get("parent_id") is None]
            if not root_candidates:
                root_candidates = [node for node in node_map.values() if node.get("parent_id") not in node_map]
            root_node = min(root_candidates, key=lambda item: item.get("id", float("inf"))) if root_candidates else None
            root_visits = root_node.get("visits", 0) if root_node is not None else 0
            try:
                total_rollouts += int(root_visits)
            except (TypeError, ValueError):
                total_rollouts += 0

            for node_id, node in node_map.items():
                effective_input = _build_effective_input(node_id, node_map, cache, set())
                response_text = _normalize_text(node.get("response"))

                total_input_tokens += count_tokens(effective_input)
                total_output_tokens += count_tokens(response_text)

    return {
        "input_file": str(input_file),
        "total_trees": trees,
        "avg_rollouts_per_tree": (total_rollouts / trees) if trees else 0.0,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "avg_input_tokens_per_tree": (total_input_tokens / trees) if trees else 0.0,
        "avg_output_tokens_per_tree": (total_output_tokens / trees) if trees else 0.0,
        "avg_input_tokens_per_rollout": (total_input_tokens / total_rollouts) if total_rollouts else 0.0,
        "avg_output_tokens_per_rollout": (total_output_tokens / total_rollouts) if total_rollouts else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Count input/output token usage for tree nodes in a JSONL file. "
            "For non-root nodes, input is recursively expanded with ancestors' input/output."
        )
    )
    parser.add_argument(
        "--input-files",
        type=Path,
        nargs="+",
        default=[Path(item) for item in DEFAULT_INPUT_FILES],
        help="One or more JSONL files to process. Defaults to all DEFAULT_INPUT_FILES.",
    )
    parser.add_argument(
        "--tokenizer-name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Hugging Face tokenizer name. Use 'whitespace' for a local quick check.",
    )
    parser.add_argument("--max-lines", type=int, default=None, help="Process at most N lines from the jsonl file.")
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("token_report.json"),
        help="Path to write the result JSON. Defaults to ./token_report.json",
    )
    args = parser.parse_args()

    count_tokens = _make_token_counter(args.tokenizer_name)
    reports = [process_jsonl(input_file, count_tokens, args.max_lines) for input_file in args.input_files]
    output_text = json.dumps({"reports": reports}, ensure_ascii=False, indent=2)

    args.output_file.write_text(output_text + "\n", encoding="utf-8")

    print(output_text)


if __name__ == "__main__":
    main()
