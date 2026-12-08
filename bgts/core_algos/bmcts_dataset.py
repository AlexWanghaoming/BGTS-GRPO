"""从BMCTS历史候选组构造固定大小GRPO数据，不把搜索剪枝当作数据删除。"""
from collections import defaultdict
import math
import statistics


def select_bmcts_data(datas, config):
    from .util import convert_to_grpo
    width = config.algo.max_child
    stop = config.model.stop or ''
    rows = []
    stats = dict(total_internal_nodes=0, pass_min_child=0, pass_min_std=0, provenance=[])
    for item in datas:
        if item.get('_error') or not item.get('node'):
            raise ValueError('BMCTS cannot build from failed or empty trajectories')
        nodes = item['node']
        tree = {n['id']: n for n in nodes}
        if len(tree) != len(nodes) or 1 not in tree:
            raise ValueError('BMCTS archive contains duplicate IDs or no root')
        seen = set()

        def visit(index):
            if index in seen:
                raise ValueError('BMCTS archive has a cycle or shared child')
            seen.add(index)
            node = tree[index]
            if not node['reward'] or any(not math.isfinite(r) or not 0 <= r <= 1 for r in node['reward']):
                raise ValueError('BMCTS archive contains missing or invalid returns')
            if not node['children_ids'] and not node['terminal']:
                raise ValueError('BMCTS archive contains unfinished leaves')
            for child in node['children_ids']:
                if tree[child]['parent_id'] != index:
                    raise ValueError('BMCTS archive parent/child mismatch')
                visit(child)

        visit(1)
        if len(seen) != len(tree):
            raise ValueError('BMCTS archive contains unreachable nodes')
        for parent in nodes:
            groups = defaultdict(list)
            for child_id in parent['children_ids']:
                child = tree[child_id]
                epoch = child.get('bmcts_candidate_epoch')
                if epoch is not None:
                    groups[epoch].append(child)
            for epoch, children in groups.items():
                stats['total_internal_nodes'] += 1
                if len(children) > width:
                    raise ValueError('BMCTS candidate group exceeds max_child')
                if len(children) != width:
                    continue
                stats['pass_min_child'] += 1
                # 使用该动作所有真实模拟回报的MC均值，与搜索状态估计的统计量一致。
                rewards = [statistics.mean(c['reward']) for c in children]
                from .build_dataset import format_penalty
                rewards = [r + format_penalty(c['execute_result']) for r, c in zip(rewards, children)]
                if statistics.pstdev(rewards) < config.dataset.min_std:
                    continue
                prompts = [c.get('generation_prompt') for c in children]
                if not prompts[0] or any(p != prompts[0] for p in prompts):
                    raise ValueError('BMCTS siblings must share their generation prompt')
                responses = [c['response'] + stop for c in children]
                if any(not c['response'].strip() for c in children):
                    raise ValueError('BMCTS archive contains empty responses')
                rows.append(convert_to_grpo(prompts[0], responses[rewards.index(max(rewards))],
                                             list(zip(responses, rewards))))
                stats['provenance'].append(dict(task=item['path'], parent_id=parent['id'],
                                                epoch=epoch, child_ids=[c['id'] for c in children]))
                stats['pass_min_std'] += 1
    return rows, stats
