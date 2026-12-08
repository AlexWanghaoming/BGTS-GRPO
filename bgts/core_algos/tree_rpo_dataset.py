"""按 TreeRPO 官方实现构造同胞组；不添加环境格式惩罚。"""
import math


def select_tree_rpo_data(datas, config):
    from .build_dataset import build_tree, compute_expect_score
    from .util import convert_to_grpo

    width = config.algo.max_child
    threshold = config.dataset.tree_rpo_min_range
    if width < 2 or not 0 < threshold <= 1:
        raise ValueError("TreeRPO requires width>=2 and 0<range threshold<=1")
    stats = dict(total_internal_nodes=0, pass_min_child=0, pass_min_std=0,
                 pass_min_range=0)
    dataset = []
    stop = config.model.stop or ""
    for item in datas:
        if item.get('_error') or not item.get('node'):
            raise ValueError("TreeRPO cannot build data from failed or empty trees")
        tree = build_tree(item['node'])
        if len(tree) != len(item['node']) or 1 not in tree:
            raise ValueError("TreeRPO tree has duplicate IDs or no root")
        seen = set()

        def validate(index):
            if index in seen:
                raise ValueError("TreeRPO tree has a cycle or shared child")
            seen.add(index)
            node = tree[index]
            children = node['children_ids']
            if len(children) > width:
                raise ValueError("TreeRPO sibling group exceeds configured width")
            if not children:
                if not node['terminal'] or not node['reward']:
                    raise ValueError("TreeRPO leaf lacks a completed rollout reward")
                if any(not math.isfinite(r) or not 0 <= r <= 1 for r in node['reward']):
                    raise ValueError("TreeRPO rewards must be finite and in [0,1]")
            for child in children:
                if tree[child]['parent_id'] != index:
                    raise ValueError("TreeRPO parent/child mismatch")
                validate(child)

        validate(1)
        if len(seen) != len(tree):
            raise ValueError("TreeRPO tree contains unreachable nodes")
        compute_expect_score([tree])
        for parent in tree.values():
            if not parent['children_ids']:
                continue
            stats['total_internal_nodes'] += 1
            children = [tree[i] for i in parent['children_ids']]
            if len(children) != width:
                continue
            stats['pass_min_child'] += 1
            rewards = [child['score'] for child in children]
            # 官方代码用 >=0.1；论文公式写作 >tau，此处遵循代码。
            if max(rewards) - min(rewards) < threshold:
                continue
            prompts = [child.get('generation_prompt') for child in children]
            if not prompts[0] or any(p != prompts[0] for p in prompts):
                raise ValueError("TreeRPO siblings must preserve identical generation prompts")
            responses = [child['response'] + stop for child in children]
            if any(not child['response'].strip() for child in children):
                raise ValueError("TreeRPO response cannot be empty")
            row = convert_to_grpo(prompts[0], responses[rewards.index(max(rewards))],
                                  list(zip(responses, rewards)))
            row['source_task'] = item['path']
            row['source_parent_id'] = parent['id']
            dataset.append(row)
            stats['pass_min_range'] += 1
    # 兼容现有 builder 的统计接口，真实口径同时单列 pass_min_range。
    stats['pass_min_std'] = stats['pass_min_range']
    return dataset, stats
