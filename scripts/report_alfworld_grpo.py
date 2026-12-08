"""Validate five ALFWorld evaluation runs per model and report mean/sample std."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics


def summarize(manifest_file):
    source = Path(__file__).resolve().parents[1] / 'skills/bgts-evaluation/scripts/aggregate_evaluations.py'
    spec = importlib.util.spec_from_file_location('evaluation_validation', source)
    validation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validation)
    manifest = json.loads(manifest_file.read_text())
    base = manifest_file.parent
    task_file = validation.resolve(base, manifest['test_tasks'])
    tasks = json.loads(task_file.read_text())
    if len(tasks) != len(set(tasks)) or len(tasks) != 134:
        raise ValueError('Require exactly 134 distinct ALFWorld test tasks')
    results = {}
    used_dirs = set()
    for label, entry in manifest['models'].items():
        runs = entry['runs']
        if len(runs) != 5 or len({r['seed'] for r in runs}) != 5:
            raise ValueError(f'{label}: require five distinct seeds')
        per_run = []
        for run in runs:
            directory = validation.resolve(base, run['results_dir'])
            if directory in used_dirs:
                raise ValueError('Evaluation directory reused')
            used_dirs.add(directory)
            metrics, sources = validation.load_run(directory, set(tasks), 'alfworld')
            per_run.append(dict(seed=run['seed'], metrics=metrics, sources=sources))
        summary = {key: dict(mean=statistics.mean(r['metrics'][key] for r in per_run),
                             std=statistics.stdev(r['metrics'][key] for r in per_run))
                   for key in validation.ORDER + ['avg']}
        results[label] = dict(checkpoint=entry['checkpoint'], hf_export=entry['hf_export'],
                              training_data=entry['training_data'], per_run=per_run, summary=summary)
    if not results:
        raise ValueError('No models')
    report = dict(protocol=manifest['protocol'], tasks=134, repetitions=5, std_ddof=1,
                  test_tasks_sha256=validation.digest(task_file), models=results)
    keys = validation.ORDER + ['avg']
    lines = ['# ALFWorld GRPO 评估报告', '', '每模型134个测试任务，独立评估5轮。SR单位为%，标准差为百分点，ddof=1。', '',
             '| 模型 | ' + ' | '.join(keys) + ' |', '|---|' + '---:|' * len(keys)]
    for label, result in results.items():
        lines.append('| ' + label + ' | ' + ' | '.join(
            f'{result["summary"][key]["mean"]:.2f} ± {result["summary"][key]["std"]:.2f}' for key in keys) + ' |')
    lines += ['', '## 运行协议', '', '```json', json.dumps(manifest['protocol'], ensure_ascii=False, indent=2), '```', '',
              '## 逐轮整体SR', '', '| 模型 | seed | avg SR |', '|---|---:|---:|']
    for label, result in results.items():
        for run in result['per_run']:
            lines.append(f'| {label} | {run["seed"]} | {run["metrics"]["avg"]:.4f} |')
    lines += ['', '## 简要分析', '']
    if len(results) == 2:
        first, second = results
        delta = results[first]['summary']['avg']['mean'] - results[second]['summary']['avg']['mean']
        lines.append(f'- {first} 与 {second} 的整体SR均值相差 {delta:+.2f} 个百分点；未进行显著性检验。')
        gaps = {key: results[first]['summary'][key]['mean'] - results[second]['summary'][key]['mean'] for key in validation.ORDER}
        for key in sorted(gaps, key=lambda key: abs(gaps[key]), reverse=True)[:2]:
            lines.append(f'- {key} 子任务的均值差为 {gaps[key]:+.2f} 个百分点（{first} 减 {second}）。')
    budget_note = ('- 本次优化BGTS与MCTS使用相同1000个训练任务，每任务均为50次实际rollout。'
                   if manifest['protocol'].get('sampling_audit', {}).get('all_tasks_exactly_50')
                   else '- BGTS原始1000棵树有281棵不足50次rollout，MCTS均为50次；这不是严格等实际采样预算对比。')
    lines += ['- 五轮是同一训练checkpoint的评估重复，不代表五个独立训练seed。',
              budget_note,
              '- 每组数据训练1个epoch，数据量不同，因此训练更新步数也不同。', '', '## 产物', '']
    for label, result in results.items():
        lines += [f'- {label}：训练数据 `{result["training_data"]}`；checkpoint `{result["checkpoint"]}`；HF模型 `{result["hf_export"]}`。']
    return report, '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    report, markdown = summarize(args.manifest.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'evaluation-results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (args.output_dir / 'evaluation-report.md').write_text(markdown)
    print(markdown)


if __name__ == '__main__':
    main()
