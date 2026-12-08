"""Run the ALFWorld BGTS V2/MCTS equal-group ablation on existing datasets.

Uses fresh checkpoints and output directories; never resamples environment trees.
"""
import argparse
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
import random
import subprocess


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normalized(config):
    value = copy.deepcopy(config)
    for section, key in [('data', 'train_files'), ('data', 'val_files'),
                         ('trainer', 'save_checkpoint_path'), ('trainer', 'experiment_name')]:
        value[section].pop(key, None)
    value['worker']['rollout'].pop('env_config', None)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--run-id', default='alfworld_equal_groups_20261027')
    args = parser.parse_args()
    root = args.project_root.resolve()
    os.chdir(root)
    run = args.run_id
    cfgdir, logs, reports = [root / name / run for name in ('configs', 'run_logs', 'reports')]
    # The launcher may create the log directory, but a prepared config must be new.
    cfgdir.mkdir()
    logs.mkdir(exist_ok=True)
    reports.mkdir()
    status = logs / 'pipeline.status'

    def write(path, value):
        Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

    def execute(command, log_name, env=None):
        write(logs / (log_name + '.command.json'), {'argv': command, 'environment': env})
        with (logs / log_name).open('w') as output:
            subprocess.run(command, cwd=root, env=dict(os.environ, **(env or {})),
                           stdout=output, stderr=subprocess.STDOUT, check=True)

    def free(gpus):
        for gpu in gpus:
            used = int(subprocess.check_output(['nvidia-smi', f'--id={gpu}',
                       '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True))
            assert used < 100, (gpu, used, 'Do not stop unrelated jobs')

    try:
        from jinja2 import Template
        import numpy as np
        from omegaconf import OmegaConf
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer
        from verl.utils.dataset import RLHFDataset

        status.write_text('AUDITING_AND_SELECTING_DATA\n')
        original = root / 'configs/grpo_20261026'
        v2 = root / 'configs/bgts_look_pick2_20261026_v2'
        base = OmegaConf.to_container(OmegaConf.load(original / 'train-mcts.yaml'), resolve=True)
        assert normalized(base) == normalized(OmegaConf.to_container(
            OmegaConf.load(v2 / 'train-beam_search.yaml'), resolve=True))
        assert base['trainer']['total_epochs'] == 1 and base['data']['rollout_batch_size'] == 64
        assert not base['worker']['rollout']['on_policy']
        assert (original / 'test-tasks.json').read_bytes() == (v2 / 'test-tasks.json').read_bytes()
        tokenizer = AutoTokenizer.from_pretrained(base['worker']['actor']['model']['model_path'])
        template = Template(Path(base['data']['format_prompt']).read_text().strip())
        sources = {
            'beam_search': root / 'dataset/bgts_look_pick2_20261026_v2/beam_search/train.parquet',
            'mcts': root / 'dataset/grpo_20261026/mcts/train.parquet',
        }
        pools, audits = {}, {}
        for algorithm, source in sources.items():
            table = pq.read_table(source)
            rows = table.to_pylist()
            eligible, response_max = [], 0
            for index, row in enumerate(rows):
                group = json.loads(row['rollout'])
                assert len(group) == 4 and all(isinstance(item[0], str) for item in group)
                rewards = np.asarray([item[1] for item in group], dtype=float)
                assert np.isfinite(rewards).all()
                # Same population-std and strict inequalities as online filtering.
                assert base['algorithm']['filter_low'] < np.std(rewards) < base['algorithm']['filter_high']
                response_max = max(response_max, *(len(tokenizer.encode(item[0], add_special_tokens=False))
                                                    for item in group))
                prompt = tokenizer.apply_chat_template(
                    [{'role': 'user', 'content': template.render(content=row['problem'])}],
                    add_generation_prompt=True, tokenize=False)
                if len(tokenizer.encode(prompt, add_special_tokens=False)) <= base['data']['max_prompt_length']:
                    eligible.append(index)
            assert response_max < base['data']['max_response_length']  # leave EOS room
            actual = RLHFDataset(data_path=str(source), tokenizer=tokenizer, processor=None,
                prompt_key='problem', answer_key='ground_truth', max_prompt_length=2048,
                format_prompt=base['data']['format_prompt'], filter_overlong_prompts=True,
                filter_overlong_prompts_workers=4)
            assert len(actual) == len(eligible)
            pools[algorithm] = (table, eligible)
            audits[algorithm] = dict(source=str(source), source_sha256=sha(source),
                original_groups=len(rows), length_eligible=len(eligible),
                overlong_groups=len(rows)-len(eligible), max_response_tokens=response_max,
                online_std_filter_rejects=0)
        count = min(len(pool[1]) for pool in pools.values())
        assert count >= 64
        expected_steps = count // base['data']['rollout_batch_size']
        for algorithm, (table, eligible) in pools.items():
            selected = (sorted(random.Random(1).sample(eligible, count))
                        if len(eligible) > count else list(eligible))
            target = root / f'dataset/{run}/{algorithm}/train.parquet'
            target.parent.mkdir(parents=True)
            pq.write_table(table.take(selected), target)
            # Selection is independent of test outcomes, task category, and reward size.
            write(target.parent / 'selection.json', dict(seed=1, source=str(sources[algorithm]),
                source_sha256=audits[algorithm]['source_sha256'], source_row_indices=selected))
            audits[algorithm].update(selected_groups=count, selected_sha256=sha(target),
                train_parquet=str(target), selection_manifest=str(target.parent / 'selection.json'),
                expected_steps=expected_steps, groups_used=expected_steps*64,
                groups_dropped_by_drop_last=count % 64)
            config = copy.deepcopy(base)
            config['data']['train_files'] = str(target)
            config['data']['val_files'] = str(root / f'dataset/{run}/test_eval.parquet')
            config['worker']['rollout']['env_config'] = str(cfgdir / 'build.yaml')
            config['trainer']['save_checkpoint_path'] = str(root / f'saves/{run}/{algorithm}')
            config['trainer']['experiment_name'] = f'{run}-{algorithm}'
            assert normalized(config) == normalized(base)
            OmegaConf.save(OmegaConf.create(config), cfgdir / f'train-{algorithm}.yaml')
        for name in ['build.yaml', 'eval-env.yaml', 'smoke-eval.yaml', 'test-tasks.json']:
            (cfgdir / name).write_bytes((original / name).read_bytes())
        validation = root / f'dataset/{run}/test_eval.parquet'
        validation.write_bytes((root / 'dataset/grpo_20261026/test_eval.parquet').read_bytes())
        tasks = json.loads((cfgdir / 'test-tasks.json').read_text())
        assert len(tasks) == len(set(tasks)) == 134
        protocol = json.loads((original / 'run-manifest.json').read_text())
        protocol.update(run_id=run, experiment='BGTS V2 versus MCTS equal eligible group count',
            selection_seed=1, selection='Uniform without replacement over length-eligible BGTS V2 groups; all MCTS groups',
            data=audits, expected_training_steps_per_model=expected_steps,
            training_config_normalized_equal=True, no_new_tree_sampling=True,
            checkpoint_selection='last checkpoint, never selected by test results')
        protocol['sampling_audit'] = json.loads((v2 / 'run-manifest.json').read_text())['sampling_audit']
        write(cfgdir / 'run-manifest.json', protocol)
        write(reports / 'data-audit.json', audits)
        frozen = {str(path.relative_to(root)): sha(path) for path in [
            root / 'verl/trainer/ray_trainer.py', root / 'verl/trainer/data_loader.py',
            root / 'verl/workers/rollout/vllm_rollout_spmd.py', root / 'verl/utils/dataset.py',
            root / 'verl/workers/sharding_manager/fsdp_vllm.py',
            root / 'scripts/run_alfworld_grpo_eval.py', root / 'scripts/report_alfworld_grpo.py',
            root / 'scripts/run_equal_group_experiment.py']}
        write(cfgdir / 'source-sha256.json', frozen)
        python = str(root / '.venv-grpo/bin/python')
        for algorithm in sources:
            free(['1', '2'])
            status.write_text(f'TRAINING:{algorithm}\n')
            env = dict(CUDA_VISIBLE_DEVICES='1,2', VLLM_USE_V1='0', RAY_ADDRESS='local',
                       RAY_TMPDIR=f'{tempfile.gettempdir()}/eqg-{algorithm[:2]}', TOKENIZERS_PARALLELISM='false')
            execute([python, '-m', 'verl.trainer.main', f'config={cfgdir}/train-{algorithm}.yaml'],
                    f'train-{algorithm}.log', env)
            output = root / f'saves/{run}/{algorithm}'
            tracker = json.loads((output / 'checkpoint_tracker.json').read_text())
            actor = Path(tracker['last_actor_path'])
            assert actor.parent.name == f'global_step_{expected_steps}'
            assert list(actor.glob('model_world_size_*_rank_*.pt'))
            (output / 'TRAIN_COMPLETE').write_text(str(actor)+'\n')
            status.write_text(f'EXPORTING:{algorithm}\n')
            execute([python, 'scripts/model_merger.py', '--local_dir', str(actor)], f'export-{algorithm}.log')
            hf = actor / 'huggingface'
            assert (hf / 'config.json').exists() and list(hf.glob('*.safetensors'))
            (output / 'EXPORT_COMPLETE').write_text(str(hf)+'\n')
        free(['1', '4'])
        status.write_text('EVALUATING_BOTH_MODELS_FIVE_SEEDS\n')
        processes = []
        for algorithm, name, gpu, port in [('beam_search', 'bgts', '4', 36023), ('mcts', 'mcts', '1', 36021)]:
            command = [python, 'scripts/run_alfworld_grpo_eval.py', '--project-root', str(root),
                '--run-id', run, '--gpu-ids', gpu, '--env-api', f'http://127.0.0.1:{port}',
                '--status-name', name, '--jobs', *[f'{algorithm}:{seed}' for seed in range(1, 6)]]
            with (logs / f'eval-{name}.log').open('w') as output:
                process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            (logs / f'eval-{name}.PID').write_text(str(process.pid))
            processes.append(process)
        codes = [process.wait() for process in processes]
        assert codes == [0, 0], codes
        manifest = dict(test_tasks=str(cfgdir / 'test-tasks.json'), protocol=protocol, models={})
        for name in ['bgts', 'mcts']:
            part = json.loads((cfgdir / f'evaluation-manifest-{name}.json').read_text())
            manifest['models'].update(part['models'])
        manifest['models']['BGTS-V2-GRPO-equal-groups'] = manifest['models'].pop('BGTS-GRPO')
        write(cfgdir / 'evaluation-manifest.json', manifest)
        execute([python, 'scripts/report_alfworld_grpo.py', '--manifest',
                 str(cfgdir / 'evaluation-manifest.json'), '--output-dir', str(reports)], 'report.log')
        report_path = reports / 'evaluation-report.md'
        report_path.write_text(report_path.read_text().replace(
            '- 每组数据训练1个epoch，数据量不同，因此训练更新步数也不同。',
            f'- 等量实验：每模型{count}组，1 epoch、{expected_steps}步；'
            f'实际各使用{expected_steps*64}组，drop_last各丢弃{count % 64}组。'))
        assert all(sha(root / path) == digest for path, digest in frozen.items()), 'Source changed during experiment'
        status.write_text('COMPLETE:AWAITING_FINAL_AGENT_AUDIT\n')
    except BaseException as error:
        status.write_text(f'FAILED:{type(error).__name__}:{error}\n')
        raise


if __name__ == '__main__':
    main()
