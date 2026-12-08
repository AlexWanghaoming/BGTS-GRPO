"""将三种方法的训练和评估排队，保留其他项目进程，每五秒检测空闲 GPU。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    run = 'webshop_1000_grpo_20261027'
    logs = root / 'run_logs' / run
    cfg = root / 'configs' / run
    source = root / 'runs' / run / 'source'
    algorithms = ['beam_search', 'mcts', 'coat']
    env = dict(os.environ, WEBSHOP_URL='http://127.0.0.1:3002', PYTHONUNBUFFERED='1')
    repairs, jobs, finished, blocked = {}, {}, {}, {}
    ready = {'beam_search'}
    lock = (logs / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    template = (logs / 'run_bgts_priority.py').read_text()

    def save():
        state = {'checked_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 'poll_seconds': 5, 'ready': sorted(ready), 'blocked': blocked,
                 'running': {a: {'pid': j[0].pid, 'gpu': j[1]} for a, j in jobs.items()},
                 'repairing': {a: {'pid': j[0].pid, 'attempt': j[2]} for a, j in repairs.items()},
                 'finished': finished,
                 'pending': [a for a in algorithms if a not in jobs and a not in finished and a not in blocked]}
        p = logs / 'queue-status.json'
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        tmp.replace(p)

    def repair(a, attempt):
        log = (logs / f'queue-repair-{a}-{attempt}.log').open('w')
        command = [root / '.venv-coat/bin/python', '-m', 'bgts.core_algos.rollout_comparison',
                   '--manifest', cfg / f'{a}-manifest.json', '--algorithm', a,
                   '--output', root / 'datas' / run / f'{a}.jsonl', '--workers', '2']
        process = subprocess.Popen([str(x) for x in command], cwd=source, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        repairs[a] = (process, log, attempt)
        print('REPAIR_STARTED', a, attempt, process.pid, flush=True)

    def validate_tasks(a):
        expected = set(json.loads((cfg / f'{a}-manifest.json').read_text())['tasks'])
        seen = set()
        for line in (root / 'datas' / run / f'{a}.jsonl').open():
            x = json.loads(line)
            assert '_error' not in x and x['path'] not in seen and x.get('node')
            seen.add(x['path'])
        return seen == expected

    def available():
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                          '--format=csv,noheader,nounits'], text=True)
        return [int(l.split(',')[0]) for l in output.splitlines() if int(l.split(',')[1]) < 100]

    def launch(a, gpu, reservation):
        training_devices = ','.join(map(str, gpu))
        evaluation_device = str(gpu[0])
        s = template.replace("algorithms = ['beam_search']", f"algorithms = ['{a}']")
        s = s.replace("/ 'bgts-priority'", f"/ 'queue-{a}'")
        s = s.replace('bgts-priority-manifest.json', f'queue-{a}-manifest.json')
        s = s.replace('bgts-priority.status', f'queue-{a}.status')
        s = s.replace('wait_gpus([1, 4])', f'wait_gpus({gpu!r})')
        s = s.replace('wait_gpus([4])', f'wait_gpus([{evaluation_device}])')
        s = s.replace(", '1,4')", f", '{training_devices}')").replace(", '4')", f", '{evaluation_device}')")
        s = s.replace('conf.algorithm.online_filtering = False',
                      'conf.algorithm.online_filtering = False\n'
                      '        conf.trainer.n_gpus_per_node = 2\n'
                      '        conf.worker.actor.global_batch_size = 64')
        s = s.replace('attempt_2', 'queue_attempt_3')
        s = s.replace('smoke_attempt2', 'smoke_queue_dual3')
        s = s.replace('SMOKE_ATTEMPT2_COMPLETE.json', 'SMOKE_QUEUE3_COMPLETE.json')
        script = logs / f'queue-worker-{a}.py'
        compile(s, str(script), 'exec')
        script.write_text(s)
        for prefix in ['smoke-train', 'train']:
            old = logs / f'{prefix}-{a}.log'
            archive = logs / f'{prefix}-{a}.before-queue.log'
            if old.exists() and not archive.exists():
                shutil.copy2(old, archive)
        log = (logs / f'queue-{a}-driver.log').open('a')
        process = subprocess.Popen([str(root / '.venv-grpo/bin/python'), '-u', str(script),
                                    '--root', str(root)], cwd=root, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        jobs[a] = (process, gpu, reservation, log)
        print('JOB_STARTED', a, 'gpu', gpu, 'pid', process.pid, flush=True)

    (cfg / 'gpu-queue-protocol.json').write_text(json.dumps({
        'algorithms': algorithms, 'poll_seconds': 5, 'idle_memory_threshold_mib': 100,
        'gpus_per_training_job': 2, 'gpus_per_evaluation_job': 1, 'actor_batch_groups': 64,
        'effective_actor_update_responses': 256, 'groups_per_rollout_batch': 64,
        'offline_std_filter': 0.1, 'online_filtering': False,
        'epochs': 1, 'evaluation_tasks': 500, 'evaluation_seeds': [1, 2, 3, 4, 5],
        'catalog': 'small', 'goal_mode': 'synthetic',
        'note': '框架将 actor.global_batch_size 乘以 n=4；保持原配置 64 个 group、256 条响应的更新批次。不停止其他项目进程。'
    }, ensure_ascii=False, indent=2))
    for a in ['mcts', 'coat']:
        repair(a, 1)
    while len(finished) + len(blocked) < len(algorithms):
        for a, (process, log, attempt) in list(repairs.items()):
            if process.poll() is None:
                continue
            log.close()
            del repairs[a]
            try:
                complete = validate_tasks(a)
            except Exception as exc:
                blocked[a] = f'树校验失败：{exc}'
                continue
            if complete:
                ready.add(a)
                print('REPAIR_COMPLETE', a, flush=True)
            elif attempt < 3:
                repair(a, attempt + 1)
            else:
                blocked[a] = '三次补跑后任务清单仍不完整'
        for a, (process, gpu, reservation, log) in list(jobs.items()):
            if (root / 'saves' / run / a / 'EXPORT_COMPLETE.json').exists():
                for held in reservation[1:]:
                    held.close()
                del reservation[1:]
            if process.poll() is None:
                continue
            log.close()
            for held in reservation:
                held.close()
            del jobs[a]
            report = root / 'reports' / run / f'queue-{a}' / 'evaluation-results.json'
            if process.returncode == 0 and report.exists():
                finished[a] = str(report)
            else:
                blocked[a] = f'训练或评估退出码 {process.returncode}，查看 queue-{a}-driver.log'
        free = available()
        for offset in range(0, len(free) - 1, 2):
            gpu = free[offset:offset + 2]
            pending = [a for a in algorithms if a in ready and a not in jobs
                       and a not in finished and a not in blocked]
            if not pending:
                break
            reservation = []
            try:
                for index in gpu:
                    held = (root / 'run_logs' / f'webshop-gpu-{index}.lock').open('a')
                    reservation.append(held)
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                for held in reservation:
                    held.close()
                continue
            if not set(gpu).issubset(available()):
                for held in reservation:
                    held.close()
                continue
            launch(pending[0], gpu, reservation)
        save()
        if len(finished) + len(blocked) < len(algorithms):
            time.sleep(5)
    save()


if __name__ == '__main__':
    main()
