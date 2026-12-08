"""执行已固定任务清单的 WebShop small 采样、离线 GRPO 和五轮评估。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
import tempfile
from pathlib import Path
import statistics
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run-id', default='webshop_1000_grpo_20261027')
    args = parser.parse_args()
    root = args.root.resolve()
    run = args.run_id
    source = root / 'runs' / run / 'source'
    sys.path.insert(0, str(source))
    os.environ['WEBSHOP_URL'] = 'http://127.0.0.1:3002'
    from omegaconf import OmegaConf
    import pandas as pd
    from transformers import AutoTokenizer
    from bgts.core_algos.configs import Config
    from bgts.core_algos.build_dataset import select_grpo_data, format_penalty

    cfgdir = root / 'configs' / run
    logs = root / 'run_logs' / run
    trees = root / 'datas' / run
    data = root / 'dataset' / run
    saves = root / 'saves' / run
    reports = root / 'reports' / run
    for directory in [logs, trees, data, saves, reports]:
        directory.mkdir(parents=True, exist_ok=True)
    python = root / '.venv-grpo/bin/python'
    sample_python = root / '.venv-coat/bin/python'
    algorithms = ['mcts', 'beam_search', 'coat']
    labels = {'mcts': 'MCTS-GRPO', 'beam_search': 'BGTS-GRPO', 'coat': 'CoAT-GRPO'}
    environment = json.loads((cfgdir / 'environment-manifest.json').read_text())
    manifest = json.loads((cfgdir / 'run-manifest.json').read_text())
    policy = Path(manifest['policy_model'])
    test_tasks = json.loads((cfgdir / 'test-tasks.json').read_text())
    assert len(test_tasks) == len(set(test_tasks)) == 500

    def write(path, value):
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(path)

    def status(value):
        manifest['status'] = value
        write(cfgdir / 'run-manifest.json', manifest)
        (logs / 'pipeline.status').write_text(value + '\n')
        print(time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), value, flush=True)

    def digest(path):
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()

    def command_env(tag, gpus=None):
        env = dict(os.environ, WEBSHOP_URL='http://127.0.0.1:3002',
                   VLLM_USE_V1='0', RAY_ADDRESS='local',
                   RAY_TMPDIR=f'{tempfile.gettempdir()}/w{os.getpid()}-{hashlib.sha256(tag.encode()).hexdigest()[:6]}',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
        if gpus is not None:
            env['CUDA_VISIBLE_DEVICES'] = gpus
        return env

    def execute(command, tag, gpus=None, cwd=root):
        with (logs / f'{tag}.log').open('w') as log:
            subprocess.run([str(x) for x in command], cwd=cwd,
                           env=command_env(tag, gpus), stdout=log,
                           stderr=subprocess.STDOUT, check=True)

    def wait_gpus(indices):
        consecutive = 0
        while consecutive < 2:
            text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                            '--format=csv,noheader,nounits'], text=True)
            used = {int(line.split(',')[0]): int(line.split(',')[1])
                    for line in text.strip().splitlines()}
            consecutive = consecutive + 1 if all(used[i] < 100 for i in indices) else 0
            if consecutive < 2:
                time.sleep(15)

    def validate_tree(item, algorithm, cap):
        nodes = item['node']
        by_id = {n['id']: n for n in nodes}
        assert nodes and len(nodes) == len(by_id) and '_error' not in item
        roots = [n for n in nodes if n['parent_id'] is None]
        assert len(roots) == 1 and roots[0]['id'] == 1 and roots[0]['depth'] == 0
        index = int(item['path'].rsplit('_', 1)[1])
        goal = environment['goals'][index]['goal']
        assert ' '.join(goal['instruction_text'].split()) in ' '.join(roots[0]['ob'].split())
        reached, stack, leaves = set(), [1], []
        while stack:
            i = stack.pop()
            assert i not in reached
            reached.add(i)
            n = by_id[i]
            children = n['children_ids']
            assert len(children) == len(set(children)) <= 4
            assert n['reward'] and all(isinstance(r, (int, float)) and math.isfinite(r)
                                       and 0 <= r <= 1 for r in n['reward'])
            for child in children:
                assert by_id[child]['parent_id'] == i and by_id[child]['depth'] == n['depth'] + 1
            stack.extend(children)
            if not children:
                assert n['terminal']
                leaves.append(n)
            if i != 1:
                assert n.get('coat_generation_prompt')
                if algorithm == 'coat':
                    assert n['coat_evaluation_valid']
                    for key in ['coat_generation_score', 'coat_association_score']:
                        assert math.isfinite(n[key]) and 0 <= n[key] <= 1
            assert not any(s in str(n.get('execute_result', '')) for s in
                           ['Internal Server Error', 'Traceback (most recent call last)', '<!DOCTYPE HTML'])
        assert reached == set(by_id)
        meta = item['comparison']
        assert meta['algorithm'] == algorithm and meta['env_actions'] == len(nodes) - 1
        assert meta['completed_rollouts'] == len(leaves) == len(roots[0]['reward'])
        assert 0 < meta['completed_rollouts'] <= meta['rollout_budget'] == cap
        return roots[0], leaves

    def collect(smoke=False):
        jobs = []
        for algorithm in algorithms:
            path = trees / 'smoke' / f'{algorithm}.jsonl' if smoke else trees / f'{algorithm}.jsonl'
            m = json.loads((cfgdir / f'{algorithm}-manifest.json').read_text())
            if smoke:
                m['tasks'] = m['tasks'][:2]
                m['config']['algo']['max_simulations'] = 5
            cap = m['config']['algo']['max_simulations']
            if path.exists():
                seen = set()
                for line in path.open():
                    d = json.loads(line)
                    validate_tree(d, algorithm, cap)
                    assert d['path'] in m['tasks'] and d['path'] not in seen
                    seen.add(d['path'])
            name = ('smoke-' if smoke else '') + algorithm
            resolved = cfgdir / f'{name}-sampling.json'
            write(resolved, m)
            log = (logs / f'{name}-collection.log').open('a')
            command = [sample_python, '-m', 'bgts.core_algos.rollout_comparison',
                       '--manifest', resolved, '--algorithm', algorithm,
                       '--output', path, '--workers', '2' if smoke else '8']
            process = subprocess.Popen([str(x) for x in command], cwd=source,
                                       env=command_env(name), stdout=log, stderr=subprocess.STDOUT)
            jobs.append((algorithm, process, log, path, m))
            manifest.setdefault('sampling_processes', []).append(
                {'phase': name, 'pid': process.pid, 'command': [str(x) for x in command]})
            print('COLLECTION_STARTED', name, process.pid, flush=True)
        write(cfgdir / 'run-manifest.json', manifest)
        codes = [process.wait() for _, process, _, _, _ in jobs]
        errors = []
        for (algorithm, process, log, path, m), code in zip(jobs, codes):
            log.close()
            if code != 0:
                errors.append(f'{algorithm}: exit={code}')
                continue
            actual = set()
            for line in path.open():
                d = json.loads(line)
                validate_tree(d, algorithm, m['config']['algo']['max_simulations'])
                assert d['path'] not in actual
                actual.add(d['path'])
            missing = set(m['tasks']) - actual
            if missing:
                errors.append(f'{algorithm}: {len(missing)} missing tasks; inspect errors before retrying')
            elif actual != set(m['tasks']):
                errors.append(f'{algorithm}: unexpected task IDs')
        if errors:
            raise RuntimeError('; '.join(errors))

    def build(algorithm):
        path = trees / f'{algorithm}.jsonl'
        folder = data / algorithm
        folder.mkdir(exist_ok=True)
        marker = folder / 'build-report.json'
        if marker.exists():
            report = json.loads(marker.read_text())
            assert report['source_sha256'] == digest(path)
            assert report['parquet_sha256'] == digest(folder / 'valid_groups.parquet')
            return report
        m = json.loads((cfgdir / f'{algorithm}-manifest.json').read_text())
        conf = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Config), m['config']))
        assert conf.dataset.min_std == .1 and conf.algo.max_child == 4
        rows, seen, provenance, stats, actual = [], {}, [], Counter(), set()
        budgets, stop_reasons = Counter(), Counter()
        helper = importlib.util.spec_from_file_location('group_counter', logs / 'count_groups.py')
        counter = importlib.util.module_from_spec(helper)
        helper.loader.exec_module(counter)
        independent = Counter()
        for line in path.open():
            item = json.loads(line)
            rootnode, leaves = validate_tree(item, algorithm, 50)
            assert item['path'] not in actual
            actual.add(item['path'])
            independent.update(counter.count_tree(item, 4, .1))
            groups, counts = select_grpo_data([item], conf)
            stats.update(counts)
            by_id = {n['id']: n for n in item['node']}
            parents = defaultdict(list)
            for parent in item['node']:
                if parent['terminal'] or len(parent['children_ids']) < 4:
                    continue
                children = [by_id[i] for i in parent['children_ids']]
                response_rewards = [(c['response'] + conf.model.stop if len(c['response']) < 2000
                                     else c['response'], c['score'] + format_penalty(c['execute_result']))
                                    for c in children]
                parents[(children[0]['coat_generation_prompt'], json.dumps(response_rewards))].append(
                    {'parent': parent['id'], 'children': parent['children_ids']})
            for row in groups:
                candidates = json.loads(row['rollout'])
                assert len(candidates) == len({r[0] for r in candidates}) == 4
                assert statistics.pstdev(r[1] for r in candidates) >= .1
                assert row['ground_truth'] == max(candidates, key=lambda x: x[1])[0]
                matching = parents[(row['problem'], row['rollout'])]
                assert matching
                key = json.dumps(row)
                if key not in seen:
                    seen[key] = len(rows)
                    rows.append(row)
                provenance.append({'row': seen[key], 'task': item['path'], 'parents': matching})
            budgets[item['comparison']['completed_rollouts']] += 1
            stop_reasons.update(n['stop_reason'] for n in leaves)
        assert actual == set(m['tasks']) and len(actual) == 1000
        assert stats['pass_min_child'] == independent['before_std']
        assert stats['pass_min_std'] == independent['after_std']
        assert len(rows) >= 64, f'{algorithm}: insufficient training groups ({len(rows)})'
        parquet = folder / 'valid_groups.parquet'
        pd.DataFrame(rows).to_parquet(parquet, index=False)
        assert pd.read_parquet(parquet).to_dict('records') == rows
        (folder / 'provenance.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in provenance))
        tokenizer = AutoTokenizer.from_pretrained(policy)
        prompt_lengths = [len(tokenizer.apply_chat_template(
            [{'role': 'user', 'content': r['problem']}], add_generation_prompt=True)) for r in rows]
        response_lengths = [len(tokenizer.encode(text, add_special_tokens=False))
                            for row in rows for text, _ in json.loads(row['rollout'])]
        prompt_limit = max(2048, math.ceil(max(prompt_lengths) / 256) * 256)
        response_limit = max(512, math.ceil((max(response_lengths) + 1) / 128) * 128)
        report = {'source': str(path), 'source_sha256': digest(path), 'trees': 1000,
                  'stats': dict(stats), 'independent_counts': dict(independent),
                  'rows': len(rows), 'duplicates_removed': stats['pass_min_std'] - len(rows),
                  'parquet': str(parquet), 'parquet_sha256': digest(parquet),
                  'max_prompt_tokens': max(prompt_lengths), 'max_response_tokens': max(response_lengths),
                  'max_prompt_length': prompt_limit, 'max_response_length': response_limit,
                  'length_filtered_rows': 0, 'rollout_distribution': dict(budgets),
                  'leaf_stop_reasons': dict(stop_reasons)}
        write(marker, report)
        return report

    validation_spec = importlib.util.spec_from_file_location(
        'evaluation_validation', root / 'skills/bgts-evaluation/scripts/aggregate_evaluations.py')
    validation = importlib.util.module_from_spec(validation_spec)
    validation_spec.loader.exec_module(validation)

    def evaluate(hf, algorithm, seed, tasks, smoke=False):
        folder = saves / 'evaluation' / algorithm / ('smoke' if smoke else f'seed_{seed}')
        marker = folder / 'COMPLETE.json'
        if marker.exists():
            record = json.loads(marker.read_text())
            assert record['checkpoint'] == str(hf)
            validation.load_run(Path(record['results_dir']), set(tasks), 'webshop')
            return record
        for attempt in range(1, 4):
            attempt_dir = folder / f'attempt_{attempt}'
            if attempt_dir.exists():
                continue
            attempt_dir.mkdir(parents=True)
            eval_data = data / ('smoke_eval.parquet' if smoke else 'test_eval.parquet')
            eval_config = OmegaConf.load(cfgdir / 'eval-env.yaml')
            eval_config.env.env_num = len(tasks)
            eval_config.env.env_paths = tasks
            eval_config.method.results_path = str(attempt_dir / 'results')
            env_path = attempt_dir / 'environment.yaml'
            OmegaConf.save(eval_config, env_path)
            conf = OmegaConf.load(cfgdir / 'eval-template.yaml')
            conf.data.train_files = conf.data.val_files = str(eval_data)
            conf.data.seed = seed
            conf.data.rollout_batch_size = conf.data.val_batch_size = min(8, len(tasks))
            conf.worker.actor.model.model_path = str(hf)
            conf.worker.rollout.seed = seed
            conf.worker.rollout.env_config = str(env_path)
            conf.trainer.experiment_name = f'{run}-{algorithm}-eval-{seed}'
            conf.trainer.save_checkpoint_path = str(attempt_dir)
            config_path = attempt_dir / 'trainer.yaml'
            OmegaConf.save(conf, config_path)
            wait_gpus([4])
            execute([python, '-m', 'verl.trainer.main', f'config={config_path}'],
                    f'eval-{algorithm}-{seed}-attempt{attempt}', '4')
            metrics, _ = validation.load_run(attempt_dir / 'results', set(tasks), 'webshop')
            record = {'seed': seed, 'checkpoint': str(hf), 'results_dir': str(attempt_dir / 'results'),
                      'metrics': metrics, 'tasks': len(tasks)}
            write(marker, record)
            return record
        raise RuntimeError(f'{algorithm}: seed{seed} exhausted three evaluation attempts')

    def train(algorithm, report):
        folder = saves / algorithm
        folder.mkdir(exist_ok=True)
        marker = folder / 'EXPORT_COMPLETE.json'
        if marker.exists():
            result = json.loads(marker.read_text())
            assert list(Path(result['hf_export']).glob('*.safetensors'))
            return result
        conf = OmegaConf.load(cfgdir / 'train-template.yaml')
        conf.data.train_files = report['parquet']
        conf.data.val_files = str(data / 'test_eval.parquet')
        conf.data.max_prompt_length = report['max_prompt_length']
        conf.data.max_response_length = report['max_response_length']
        conf.worker.actor.model.model_path = str(policy)
        conf.worker.rollout.env_config = str(cfgdir / 'build.yaml')
        conf.worker.rollout.seed = 1
        conf.trainer.save_checkpoint_path = str(folder / 'attempt_1')
        conf.trainer.experiment_name = f'{run}-{algorithm}'
        config_path = cfgdir / f'train-{algorithm}.yaml'
        OmegaConf.save(conf, config_path)
        smoke_marker = folder / 'SMOKE_COMPLETE.json'
        if not smoke_marker.exists():
            smoke = OmegaConf.create(OmegaConf.to_container(conf))
            smoke.trainer.max_steps = 1
            smoke.trainer.save_freq = 1
            smoke.trainer.save_checkpoint_path = str(folder / 'smoke')
            smoke_path = cfgdir / f'smoke-train-{algorithm}.yaml'
            OmegaConf.save(smoke, smoke_path)
            wait_gpus([1, 2])
            execute([python, '-m', 'verl.trainer.main', f'config={smoke_path}'], f'smoke-train-{algorithm}', '1,2')
            tracker = json.loads((folder / 'smoke/checkpoint_tracker.json').read_text())
            assert tracker['last_global_step'] == 1
            write(smoke_marker, tracker)
        wait_gpus([1, 2])
        execute([python, '-m', 'verl.trainer.main', f'config={config_path}'], f'train-{algorithm}', '1,2')
        tracker = json.loads((folder / 'attempt_1/checkpoint_tracker.json').read_text())
        expected = report['rows'] // 64
        assert tracker['last_global_step'] == expected
        actor = Path(tracker['last_actor_path'])
        assert list(actor.glob('model_world_size_*_rank_*.pt'))
        execute([python, root / 'scripts/model_merger.py', '--local_dir', actor], f'export-{algorithm}')
        hf = actor / 'huggingface'
        assert (hf / 'config.json').exists() and list(hf.glob('*.safetensors'))
        result = {'actor': str(actor), 'hf_export': str(hf), 'steps': expected,
                  'training_rows': report['rows'], 'full_batch_capacity': expected * 64,
                  'dataloader_tail_rows': report['rows'] % 64}
        write(marker, result)
        return result

    try:
        if not (cfgdir / 'PREFLIGHT_COMPLETE.json').exists():
            status('SAMPLING_PREFLIGHT')
            collect(smoke=True)
            status('EVALUATION_PREFLIGHT')
            evaluate(policy, 'sft-preflight', 1, test_tasks[:2], smoke=True)
            write(cfgdir / 'PREFLIGHT_COMPLETE.json', {'sampling': 'passed', 'evaluation': 'passed'})
        status('SAMPLING_1000_TASKS_PER_ALGORITHM')
        collect()
        status('BUILDING_GRPO_DATASETS')
        built = {a: build(a) for a in algorithms}
        manifest['datasets'] = built
        write(reports / 'synthesis-results.json', built)
        trained = {}
        for a in algorithms:
            status(f'TRAINING:{a}')
            trained[a] = train(a, built[a])
            manifest['trained_models'] = trained
        evaluated = {}
        for a in algorithms:
            status(f'EVALUATING:{a}')
            hf = Path(trained[a]['hf_export'])
            evaluate(hf, a, 1, test_tasks[:2], smoke=True)
            rounds = []
            for seed in range(1, 6):
                status(f'EVALUATING:{a}:seed_{seed}')
                rounds.append(evaluate(hf, a, seed, test_tasks))
                manifest.setdefault('evaluation_runs', {})[a] = rounds
            evaluated[a] = {'training': trained[a], 'runs': rounds,
                            'summary': {key: {'mean': statistics.mean(r['metrics'][key] for r in rounds),
                                              'std': statistics.stdev(r['metrics'][key] for r in rounds)}
                                        for key in ['SR', 'score']}}
        final = {'catalog': 'small', 'goal_mode': 'synthetic', 'tasks_per_round': 500,
                 'rounds': 5, 'sample_std_ddof': 1, 'training': 'one checkpoint per algorithm',
                 'test_tasks_sha256': digest(cfgdir / 'test-tasks.json'), 'models': evaluated}
        write(reports / 'evaluation-results.json', final)
        lines = ['# WebShop small 合成目标：GRPO 五轮评估', '',
                 '从去重后的3000目标训练池中固定取1000个目标采样；每模型500个测试目标×5轮。',
                 '这是small合成目标实验，不是标准人工指令基准。SR单位为%，标准差为百分点；score为原始reward，ddof=1。', '',
                 '| 模型 | 方差前group | 方差后group | 去重后训练组 | SR | score |',
                 '|---|---:|---:|---:|---:|---:|']
        for a in algorithms:
            s = evaluated[a]['summary']
            lines.append(f"| {labels[a]} | {built[a]['stats']['pass_min_child']} | "
                         f"{built[a]['stats']['pass_min_std']} | {built[a]['rows']} | "
                         f"{s['SR']['mean']:.2f} ± {s['SR']['std']:.2f} | "
                         f"{s['score']['mean']:.4f} ± {s['score']['std']:.4f} |")
        lines += ['', '同一checkpoint的五轮评估不等于五个训练种子；三种方法更新步数随数据量而变化。',
                  'BGTS采用原始beam_search，采样上限50次rollout，提前耗尽按实际用量记录。',
                  '训练与测试的完整目标身份不重叠，但商品或基础合成指令可能共享。']
        (reports / 'evaluation-report.md').write_text('\n'.join(lines) + '\n')
        manifest['evaluation_results'] = str(reports / 'evaluation-results.json')
        status('COMPLETE')
    except BaseException as exc:
        status(f'FAILED:{type(exc).__name__}:{exc}')
        raise


if __name__ == '__main__':
    main()
