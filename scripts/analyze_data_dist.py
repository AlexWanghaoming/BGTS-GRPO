"""Analyze how many GRPO training samples each task produces."""
import json, os, math, sys
from collections import Counter

def std(values):
    if len(values) == 0: return 0
    m = sum(values)/len(values)
    return math.sqrt(sum((v-m)**2 for v in values)/len(values))

def mean(values):
    return sum(values)/len(values) if values else 0

def format_penalty(ob):
    from bgts.env_alfworld import alfworld_error_ob
    from bgts.env_webshop import webshop_error_ob
    return -0.05 if ob in [alfworld_error_ob, webshop_error_ob, ""] else 0

def analyze_tree_file(tree_file, algo_name=""):
    samples_per_task = []
    total_nodes = 0
    success_tasks = 0
    tasks_with_data = 0
    decision_points_by_depth = Counter()
    children_count_dist = Counter()
    reward_std_dist = []
    terminal_success_dist = Counter()
    task_depths = []
    total_tasks = 0
    tasks_terminal_success = 0
    tasks_no_terminal = 0

    with open(tree_file) as f:
        for task_idx, line in enumerate(f):
            total_tasks += 1
            item = json.loads(line)
            nodes_list = item['node']
            tree = {n['id']: n for n in nodes_list}
            total_nodes += len(nodes_list)

            # Compute expect score bottom-up
            def get_expect(idx):
                node = tree[idx]
                if not node['children_ids']:
                    node['score'] = mean(node.get('reward', [0]))
                else:
                    child_scores = [get_expect(cid) for cid in node['children_ids']]
                    node['score'] = mean(child_scores)
                return node['score']
            get_expect(1)

            # Check success: does any terminal leaf have reward=1?
            has_terminal_success = False
            max_depth = 0
            for n in nodes_list:
                if n.get('terminal', False) and n.get('score', 0) >= 1.0:
                    has_terminal_success = True
                if n.get('depth', 0) > max_depth:
                    max_depth = n['depth']
            task_depths.append(max_depth)
            if has_terminal_success:
                tasks_terminal_success += 1

            root_success = tree[1].get('score', 0) > 0
            if root_success:
                success_tasks += 1

            # Select GRPO data: decision points with >=4 children and std >=0.1
            n_samples = 0
            def dfs_count(idx):
                nonlocal n_samples
                node = tree[idx]
                if node.get('terminal', False) or not node['children_ids']:
                    return
                rewards = [tree[cid]['score'] + format_penalty(tree[cid].get('execute_result','')) for cid in node['children_ids']]
                n_children = len(node['children_ids'])
                children_count_dist[n_children] += 1
                if n_children >= 4:
                    s = std(rewards)
                    reward_std_dist.append(s)
                    if s >= 0.1:
                        n_samples += 1
                        decision_points_by_depth[node['depth']] += 1
                for cid in node['children_ids']:
                    dfs_count(cid)
            dfs_count(1)

            samples_per_task.append(n_samples)
            if n_samples > 0:
                tasks_with_data += 1

    print(f'=== Data Analysis: {algo_name} ===')
    print(f'File: {os.path.basename(tree_file)}')
    print(f'Total tasks (trees): {total_tasks}')
    print(f'Total nodes across all trees: {total_nodes}')
    print(f'Avg nodes per task: {total_nodes/total_tasks:.1f}')
    print(f'Avg tree depth: {mean(task_depths):.1f}')
    print(f'Tasks with terminal success (reward=1): {tasks_terminal_success}/{total_tasks} ({tasks_terminal_success/total_tasks*100:.1f}%)')
    print(f'Tasks with root score > 0 (any partial success): {success_tasks}/{total_tasks} ({success_tasks/total_tasks*100:.1f}%)')
    print(f'Tasks producing >=1 GRPO sample: {tasks_with_data}/{total_tasks} ({tasks_with_data/total_tasks*100:.1f}%)')
    print()

    dist = Counter(samples_per_task)
    print('--- GRPO samples per task distribution ---')
    for k in sorted(dist.keys()):
        print(f'  {k:>3} samples: {dist[k]:>4} tasks ({dist[k]/total_tasks*100:>5.1f}%)')
    print(f'Total GRPO prompts (before filtrate): {sum(samples_per_task)}')
    if samples_per_task:
        print(f'Avg samples/task (all): {mean(samples_per_task):.2f}')
        non_zero = [s for s in samples_per_task if s > 0]
        if non_zero:
            print(f'Avg samples/task (with data only): {mean(non_zero):.2f}')
            print(f'Max samples in one task: {max(samples_per_task)}')
    print()

    print('--- Decision points by depth ---')
    for d in sorted(decision_points_by_depth.keys()):
        print(f'  depth {d:>2}: {decision_points_by_depth[d]:>5} decision points')
    print()

    print('--- Children count distribution (all internal nodes) ---')
    for k in sorted(children_count_dist.keys()):
        print(f'  {k} children: {children_count_dist[k]:>6} nodes ({children_count_dist[k]/sum(children_count_dist.values())*100:.1f}%)')
    print()

    if reward_std_dist:
        print(f'--- Reward std at nodes with >=4 children ---')
        print(f'  Count: {len(reward_std_dist)}')
        print(f'  min={min(reward_std_dist):.4f}, max={max(reward_std_dist):.4f}, mean={mean(reward_std_dist):.4f}')
        below = sum(1 for s in reward_std_dist if s < 0.1)
        above = sum(1 for s in reward_std_dist if s >= 0.1)
        print(f'  Below min_std=0.1 (filtered out): {below} ({below/len(reward_std_dist)*100:.1f}%)')
        print(f'  Above min_std=0.1 (kept):          {above} ({above/len(reward_std_dist)*100:.1f}%)')
    print()

    return {
        'total_tasks': total_tasks,
        'total_prompts': sum(samples_per_task),
        'tasks_with_data': tasks_with_data,
        'tasks_terminal_success': tasks_terminal_success,
        'success_rate': tasks_terminal_success/total_tasks,
        'avg_samples_per_task': mean(samples_per_task),
        'avg_depth': mean(task_depths),
        'total_nodes': total_nodes,
    }


if __name__ == '__main__':
    datas_dir = sys.argv[1] if len(sys.argv) > 1 else 'datas'
    suffix = sys.argv[2] if len(sys.argv) > 2 else '50tasks_20260728_151321'

    algos = ['mcts', 'complete_mcts', 'beam_search', 'two_level_beam', 'best_first_tree_search', 'self_eval_beam']
    all_stats = {}

    for algo in algos:
        pattern = os.path.join(datas_dir, f'alfworld-{algo}-train-*-{suffix}.jsonl')
        import glob
        matches = glob.glob(pattern)
        if not matches:
            print(f'SKIP {algo}: no file matching {pattern}\n')
            continue
        tree_file = matches[0]
        stats = analyze_tree_file(tree_file, algo)
        all_stats[algo] = stats
        print('='*60)
        print()

    # Summary table
    if all_stats:
        print('=== SUMMARY TABLE ===')
        print(f'{"Algorithm":<25} {"Tasks":>6} {"Success":>8} {"Success%":>8} {"Prompts":>8} {"Samp/Task":>9} {"AvgDepth":>8}')
        print('-'*80)
        for algo in algos:
            if algo in all_stats:
                s = all_stats[algo]
                print(f'{algo:<25} {s["total_tasks"]:>6} {s["tasks_terminal_success"]:>8} {s["success_rate"]*100:>7.1f}% {s["total_prompts"]:>8} {s["avg_samples_per_task"]:>9.2f} {s["avg_depth"]:>8.1f}')
