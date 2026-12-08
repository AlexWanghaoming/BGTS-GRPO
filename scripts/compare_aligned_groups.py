"""Compare pre/post GRPO std-filter counts on an identical task manifest."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from bgts.core_algos.build_dataset import build_tree, compute_expect_score, format_penalty


def count_tree(item, min_std=0.1):
    tree = build_tree(item['node'])
    compute_expect_score([tree])
    candidates = passed = internal = 0
    pending = [1]
    while pending:
        node = tree[pending.pop()]
        if node['terminal'] or not node['children_ids']:
            continue
        internal += 1
        pending.extend(node['children_ids'])
        rewards = [tree[c]['score'] + format_penalty(tree[c]['execute_result'])
                   for c in node['children_ids']]
        if len(rewards) >= 4:
            candidates += 1
            passed += statistics.pstdev(rewards) >= min_std
    return {'internal_nodes': internal, 'candidate_groups': candidates,
            'after_std_filter': passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--input', action='append', required=True, help='LABEL=JSONL')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    paths = json.loads(args.tasks.read_text())
    expected = set(paths)
    assert len(paths) == len(expected), 'Duplicate manifest tasks'
    results = []
    for entry in args.input:
        label, filename = entry.split('=', 1)
        source = Path(filename)
        seen, rows, stops = set(), [], Counter()
        rollout_counts, actions = [], []
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            for raw in stream:
                digest.update(raw)
                if not raw.strip():
                    continue
                item = json.loads(raw)
                path = item['path']
                assert path in expected and path not in seen, (label, path)
                assert item['node'] and not item.get('_error'), (label, path)
                seen.add(path)
                rows.append({'path': path, **count_tree(item)})
                stops.update(n.get('stop_reason') for n in item['node'] if not n['children_ids'])
                if 'comparison' in item:
                    metadata = item['comparison']
                    actual = metadata['completed_rollouts']
                    assert actual == len(item['node'][0]['reward']) <= metadata['rollout_budget']
                    rollout_counts.append(actual)
                    actions.append(metadata['env_actions'])
        if not args.allow_partial:
            assert seen == expected, (label, 'missing', len(expected - seen))
        totals = {key: sum(row[key] for row in rows)
                  for key in ('internal_nodes', 'candidate_groups', 'after_std_filter')}
        candidates = totals['candidate_groups']
        results.append({'algorithm': label, 'trees': len(seen), 'complete': seen == expected,
                        **totals, 'removed': candidates - totals['after_std_filter'],
                        'retention_pct': 100 * totals['after_std_filter'] / candidates if candidates else 0,
                        'source': str(source), 'sha256': digest.hexdigest(),
                        'total_rollouts': sum(rollout_counts),
                        'rollout_min': min(rollout_counts) if rollout_counts else None,
                        'rollout_max': max(rollout_counts) if rollout_counts else None,
                        'tasks_below_50_rollouts': sum(count < 50 for count in rollout_counts),
                        'env_actions': sum(actions),
                        'leaf_stop_reasons': dict(stops), 'per_task': sorted(rows, key=lambda r: r['path'])})
    report = {'task_manifest_sha256': hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
              'expected_tasks': len(expected), 'min_children': 4, 'min_population_std': .1,
              'invalid_action_penalty': -.05, 'dedup_applied': False, 'results': results}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    for row in results:
        print(json.dumps({k: v for k, v in row.items() if k != 'per_task'}), flush=True)


if __name__ == '__main__':
    main()
