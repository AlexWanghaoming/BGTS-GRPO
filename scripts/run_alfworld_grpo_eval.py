"""Evaluate final exported GRPO checkpoints on a fixed 134-task ALFWorld set."""
import argparse
import importlib.util
import json
import os
import tempfile
from pathlib import Path
import subprocess
import time

from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--gpu-ids', default='4')
    parser.add_argument('--run-id', default='grpo_20261026')
    parser.add_argument('--env-api', default='http://127.0.0.1:36001')
    parser.add_argument('--jobs', nargs='+', help='Optional algorithm:seed pairs for an isolated evaluation worker')
    parser.add_argument('--status-name', default='eval')
    args = parser.parse_args()
    root = args.project_root.resolve()
    cfgdir = root / 'configs' / args.run_id
    logs = root / 'run_logs' / args.run_id
    exports = root / 'saves' / args.run_id
    tasks_file = cfgdir / 'test-tasks.json'
    tasks = json.loads(tasks_file.read_text())
    assert len(tasks) == len(set(tasks)) == 134
    helper = root / 'skills/bgts-evaluation/scripts/aggregate_evaluations.py'
    spec = importlib.util.spec_from_file_location('evaluation_validation', helper)
    validation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validation)
    run_manifest = json.loads((cfgdir / 'run-manifest.json').read_text())
    manifest = {'test_tasks': str(tasks_file), 'protocol': run_manifest, 'models': {}}
    jobs = None if args.jobs is None else {(item.split(':')[0], int(item.split(':')[1])) for item in args.jobs}
    if jobs is not None and any(a not in {'beam_search', 'mcts'} or s not in range(1, 6) for a, s in jobs):
        raise ValueError('Jobs must be beam_search:1..5 or mcts:1..5')
    status = logs / f'{args.status_name}.status'
    try:
        for algorithm, label in [('beam_search', 'BGTS-GRPO'), ('mcts', 'MCTS-GRPO')]:
            seeds = [seed for seed in range(1, 6) if jobs is None or (algorithm, seed) in jobs]
            if not seeds:
                continue
            export_marker = exports / algorithm / 'EXPORT_COMPLETE'
            status.write_text(f'WAITING_FOR_EXPORT:{algorithm}\n')
            deadline = time.monotonic() + 24 * 3600
            while not export_marker.exists():
                train_status = logs / 'train.status'
                if train_status.exists() and train_status.read_text().startswith('FAILED'):
                    raise RuntimeError(train_status.read_text())
                if time.monotonic() > deadline:
                    raise TimeoutError(f'Waiting for {algorithm} export exceeded 24h')
                time.sleep(15)
            hf = Path(export_marker.read_text().strip())
            assert (hf / 'config.json').exists() and list(hf.glob('*.safetensors'))
            entry = {'checkpoint': str(hf.parent), 'hf_export': str(hf),
                     'training_data': str(root / f'dataset/{args.run_id}/{algorithm}/train.parquet'), 'runs': []}
            for seed in seeds:
                status.write_text(f'RUNNING:{algorithm}:seed_{seed}\n')
                run_dir = exports / 'evaluation' / algorithm / f'seed_{seed}'
                marker = run_dir / 'COMPLETE.json'
                if marker.exists():
                    run = json.loads(marker.read_text())
                    assert run['checkpoint'] == str(hf)
                    validation.load_run(Path(run['results_dir']), set(tasks), 'alfworld')
                    entry['runs'].append(run)
                    continue
                attempt = 1
                while (run_dir / f'attempt_{attempt}').exists():
                    attempt += 1
                if attempt > 3:
                    raise RuntimeError(f'{algorithm} seed {seed} exceeded 3 attempts')
                attempt_dir = run_dir / f'attempt_{attempt}'
                attempt_dir.mkdir(parents=True)
                env_cfg = OmegaConf.load(cfgdir / 'eval-env.yaml')
                env_cfg.method.results_path = str(attempt_dir / 'results')
                env_path = attempt_dir / 'environment.yaml'
                OmegaConf.save(env_cfg, env_path)
                cfg = OmegaConf.load(cfgdir / 'smoke-eval.yaml')
                cfg.data.train_files = cfg.data.val_files = str(root / f'dataset/{args.run_id}/test_eval.parquet')
                cfg.data.rollout_batch_size = cfg.data.val_batch_size = 8
                cfg.data.seed = seed
                cfg.worker.actor.model.model_path = str(hf)
                cfg.worker.rollout.env_config = str(env_path)
                cfg.worker.rollout.seed = seed
                cfg.trainer.save_checkpoint_path = str(attempt_dir)
                cfg.trainer.experiment_name = f'alfworld-{algorithm}-eval-seed{seed}'
                cfg_path = attempt_dir / 'trainer.yaml'
                OmegaConf.save(cfg, cfg_path)
                process_env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu_ids,
                                   VLLM_USE_V1='0', RAY_ADDRESS='local',
                                   RAY_TMPDIR=f'{tempfile.gettempdir()}/bge-{os.getpid()}-{algorithm[:2]}-{seed}-{attempt}',
                                   ALFWORLD_API_URL=args.env_api, TOKENIZERS_PARALLELISM='false')
                with (attempt_dir / 'eval.log').open('w') as log:
                    subprocess.run([str(root / '.venv-grpo/bin/python'), '-m', 'verl.trainer.main',
                                    f'config={cfg_path}'], cwd=root, env=process_env,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                metrics, _ = validation.load_run(attempt_dir / 'results', set(tasks), 'alfworld')
                run = {'seed': seed, 'checkpoint': str(hf), 'results_dir': str(attempt_dir / 'results'), 'metrics': metrics}
                marker.write_text(json.dumps(run, indent=2)+'\n')
                entry['runs'].append(run)
                print(json.dumps({'model': label, 'seed': seed, 'metrics': metrics}), flush=True)
            manifest['models'][label] = entry
            manifest_name = 'evaluation-manifest.json' if jobs is None else f'evaluation-manifest-{args.status_name}.json'
            (cfgdir / manifest_name).write_text(json.dumps(manifest, indent=2)+'\n')
        if jobs is not None:
            status.write_text('COMPLETE:SHARD\n')
            return
        subprocess.run([str(root / '.venv-grpo/bin/python'), str(root / 'scripts/report_alfworld_grpo.py'),
                        '--manifest', str(cfgdir / 'evaluation-manifest.json'),
                        '--output-dir', str(root / 'reports' / args.run_id)], cwd=root, check=True)
        status.write_text('COMPLETE\n')
    except BaseException as error:
        status.write_text(f'FAILED:{type(error).__name__}:{error}\n')
        raise


if __name__ == '__main__':
    main()
