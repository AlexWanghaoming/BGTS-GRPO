import json
import argparse
import os
from collections import defaultdict, deque

import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from networkx.drawing.nx_pydot import graphviz_layout


def load_data(path: str):
    if path.endswith("json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    elif path.endswith("jsonl"):
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
    else:
        raise ValueError(f"Unsupported file format: {path}")


def preprocess_data(data):
    """Convert list of nodes to dict keyed by node id (same as visualize.py)."""
    processed = {}
    for item in data["node"]:
        processed[item["id"]] = item
    return processed


def add_node_edges(G, data):
    """Add all edges starting from root (id=1) using BFS - same as visualize.py."""
    queue = deque()
    queue.append(1)
    while queue:
        node_id = queue.popleft()
        for child_id in data[node_id]["children_ids"]:
            G.add_edge(node_id, child_id)
            queue.append(child_id)


def get_node_status(node):
    """Return: 'success', 'fail', 'terminal_other', or 'internal'."""
    reward = node.get("reward", [])
    is_terminal = node.get("terminal", False)
    if not is_terminal:
        return "internal"
    if not reward:
        return "terminal_other"
    last_r = reward[-1]
    if isinstance(last_r, bool):
        return "success" if last_r else "fail"
    if isinstance(last_r, (int, float)):
        return "success" if last_r > 0 else "fail"
    return "terminal_other"


def get_node_colors(G, data):
    """Return a list of colors for each node, and legend info."""
    color_map = {
        "internal": "#87CEEB",
        "success": "#90EE90",
        "fail": "#F08080",
        "terminal_other": "#FFFACD",
    }
    colors = []
    for node_id in G.nodes():
        status = get_node_status(data[node_id])
        colors.append(color_map[status])
    return colors, color_map


def visualize_tree_graph(data, output_path=None, title=None, figsize=(20, 14)):
    """
    Visualize the tree using networkx + matplotlib + graphviz (dot layout),
    with nodes colored by status, and save to PDF.
    Follows the same approach as visualize.py::visualize_tree().
    """
    G = nx.DiGraph()
    add_node_edges(G, data)

    colors, color_map = get_node_colors(G, data)

    pos = graphviz_layout(G, prog="dot")

    fig, ax = plt.subplots(figsize=figsize)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=300,
        node_color=colors,
        edge_color="#666666",
        font_size=8,
        font_weight="bold",
        arrows=True,
        arrowsize=10,
        width=0.8,
        ax=ax,
    )

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color_map["internal"], edgecolor="black", label="Internal node"),
        Patch(facecolor=color_map["success"], edgecolor="black", label="Success terminal"),
        Patch(facecolor=color_map["fail"], edgecolor="black", label="Failed terminal"),
        Patch(facecolor=color_map["terminal_other"], edgecolor="black", label="Other terminal"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10, framealpha=0.9)

    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"PDF saved to: {output_path}")
    else:
        plt.show()
        plt.close(fig)


def print_tree_stats(data, root_id=1):
    """Print statistics about the tree."""
    total_nodes = len(data)
    max_depth = 0
    terminal_count = 0
    success_count = 0
    fail_count = 0
    leaf_count = 0

    for node in data.values():
        depth = node.get("depth", 0)
        max_depth = max(max_depth, depth)
        if node.get("terminal", False):
            terminal_count += 1
            s = get_node_status(node)
            if s == "success":
                success_count += 1
            elif s == "fail":
                fail_count += 1
        if not node.get("children_ids", []):
            leaf_count += 1

    print(f"Tree Statistics (root_id={root_id}):")
    print(f"  Total nodes: {total_nodes}")
    print(f"  Max depth: {max_depth}")
    print(f"  Leaf nodes: {leaf_count}")
    print(f"  Terminal nodes: {terminal_count}")
    print(f"  Success terminals: {success_count}")
    print(f"  Failed terminals: {fail_count}")


def find_tree_by_env_id(datas, env_id):
    for data in datas:
        nodes = data["node"]
        if nodes and nodes[0].get("env_id") == env_id:
            return data
        if nodes and env_id in nodes[0].get("name", ""):
            return data
    return None


def find_tree_by_index(datas, index):
    if 0 <= index < len(datas):
        return datas[index]
    return None


def visualize_tree(env_id=None, index=None, data_path=None, output_dir=None):
    if data_path is None:
        data_path = "datas/alfworld-beam_search-1000-20260801_064124.jsonl"

    print(f"Loading data from: {data_path}")
    datas = load_data(data_path)
    print(f"Loaded {len(datas)} trees")

    if env_id is not None:
        tree_data = find_tree_by_env_id(datas, env_id)
        if tree_data is None:
            print(f"Tree with env_id containing '{env_id}' not found.")
            print("Available env names (first 10):")
            for i, d in enumerate(datas[:10]):
                name = d["node"][0].get("name", "unknown")
                print(f"  [{i}] {os.path.basename(name)}")
            if len(datas) > 10:
                print(f"  ... and {len(datas) - 10} more")
            return None
    elif index is not None:
        tree_data = find_tree_by_index(datas, index)
        if tree_data is None:
            print(f"Tree at index {index} not found (total: {len(datas)})")
            return None
    else:
        index = 0
        tree_data = datas[index]
        print(f"No env_id or index specified, using first tree (index=0)")

    processed = preprocess_data(tree_data)
    root_id = 1

    env_name = os.path.basename(
        tree_data["node"][0].get("env_id", tree_data["node"][0].get("name", "tree"))
    )
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in env_name)[:50]

    if output_dir is None:
        output_dir = "tree_visualizations"
    os.makedirs(output_dir, exist_ok=True)

    print()
    print_tree_stats(processed, root_id)
    print()

    title = f"MCTS Tree: {env_name} ({len(processed)} nodes)"
    pdf_path = os.path.join(output_dir, f"tree_{safe_name}.pdf")

    num_nodes = len(processed)
    if num_nodes < 50:
        figsize = (16, 10)
    elif num_nodes < 150:
        figsize = (24, 16)
    elif num_nodes < 300:
        figsize = (36, 22)
    else:
        figsize = (48, 28)

    visualize_tree_graph(processed, output_path=pdf_path, title=title, figsize=figsize)
    return processed


def list_available_trees(data_path=None, limit=20):
    if data_path is None:
        data_path = "datas/alfworld-beam_search-1000-20260801_064124.jsonl"
    datas = load_data(data_path)
    print(f"Total trees in {data_path}: {len(datas)}")
    print(f"\nFirst {min(limit, len(datas))} trees:")
    for i, d in enumerate(datas[:limit]):
        nodes = d["node"]
        root = nodes[0]
        name = os.path.basename(root.get("name", root.get("env_id", "unknown")))
        num_nodes = len(nodes)
        print(f"  [{i:4d}] nodes={num_nodes:4d}  {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize MCTS tree as graphical PDF using networkx + matplotlib (same as visualize.py)"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="datas/alfworld-beam_search-1000-20260801_064124.jsonl",
        help="Path to the JSONL data file",
    )
    parser.add_argument("--env_id", type=str, help="Environment ID or partial name to search for")
    parser.add_argument("--index", type=int, help="Index of the tree in the dataset")
    parser.add_argument("--list", action="store_true", help="List available trees")
    parser.add_argument("--output_dir", type=str, default="tree_visualizations",
                        help="Directory to save output PDF")

    args = parser.parse_args()

    if args.list:
        list_available_trees(args.data_path)
    else:
        visualize_tree(
            env_id=args.env_id,
            index=args.index,
            data_path=args.data_path,
            output_dir=args.output_dir,
        )
