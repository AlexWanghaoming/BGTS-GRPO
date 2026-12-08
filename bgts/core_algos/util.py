import json
import math
import random
from collections import defaultdict
from typing import Any, Optional
import pandas as pd

from ..env_webshop import WebShopPrompt
from ..env_alfworld import AlfWorldPrompt


def save_as_json(data: Any, path: str) -> None:
    with open(path, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def save_as_parquet(data: Any, save_path: str) -> None:
    df = pd.DataFrame(data)
    df.to_parquet(save_path)


def count_len(datas: list[dict]) -> None:
    result = [0] * 51
    for data in datas:
        result[len(data["qa"])] += 1

    print(f"len distribution: {result}")


def fail_count(data: list[dict]) -> None:
    count = 0
    for item in data:
        if sum(item["node"][0]["reward"]) / item["node"][0]["visits"] <= 0:
            count += 1

    print(f"fail count: {count}, data len: {len(data)}")


def rollout_count(datas: list[dict]) -> None:
    counter = defaultdict(int)
    for data in datas:
        rollout_num = data["node"][0]["visits"]
        counter[rollout_num] += 1

    print(f"rollout count: {counter}")


def load_data(path: str) -> list[dict]:
    if path.endswith("json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    elif path.endswith("jsonl"):
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line.strip()))
        return data
    else:
        raise ValueError(f"Unsupported file format: {path}")


def create_prompt(instruction: str, prompt_template: str) -> Any:
    if prompt_template == "webshop":
        Prompt = WebShopPrompt
    elif prompt_template == "alfworld":
        Prompt = AlfWorldPrompt
    else:
        raise ValueError(f"No such prompt_template: {prompt_template}")

    return Prompt(env_path="empty", task=instruction, history=[], few_shot=False)


def generate_prompts(instruction: str, response_pairs: list[tuple[str, str]], prompt_template: str, generate_all: bool=False) -> list[tuple[str, str]]:
    prompt = create_prompt(instruction, prompt_template)
    
    if not response_pairs:
        # 如果只有instruction，返回初始提示词
        return [(str(prompt), "")]

    results = []
    for response, ask in response_pairs[:-1]:
        if generate_all:
            results.append([str(prompt), response])
        prompt.update(response, ask)
    results.append([str(prompt), response_pairs[-1][0]])

    return results


def is_think(data: str) -> bool:
    words = data.split(' ')

    return len(words) > 10


def repair_response(qa_pairs: list[list[str]]) -> list[list[str]]:
    for qa in qa_pairs:
        if is_think(qa[0]) and not qa[0].startswith('> think: '):
            qa[0] = '> think: ' + qa[0][2:]

    return qa_pairs


def balance_tasks(data: list[dict], start: int=0, max_nums: float=float('inf'), select_method: Optional[str]=None) -> list[dict]:
    if select_method is None:
        select_method = "random"

    counter = defaultdict(list)
    data.sort(key=lambda x: int(x['id']))

    for item in data:
        task = get_type(item["task"])
        counter[task].append(item)
    min_task_count = min([len(item) for item in counter.values()])
    select = min(start + max_nums, min_task_count)
    print(f"min_task_count: {min_task_count}, select: {start}-{select}")

    result = []

    if select_method == "random":
        # 随机选择
        for groups in counter.values():
            result.extend(random.choices(groups, k=min_task_count))
    elif select_method == "order":
        for groups in counter.values():
            result.extend(groups[start:select])

    return result


def get_type(task: str) -> str:
    task = task.split('\n')[-1]

    if 'put' in task:
        if 'clean' in task:
            return 'clean'
        elif 'heat' in task:
            return 'heat'
        elif 'cool' in task:
            return 'cool'
        elif 'two' in task:
            return 'puttwo'
        else:
            return 'put'
    elif 'examine' in task or 'look' in task:
        return 'examine'
    else:
        raise ValueError(f"Unknown task type: {task}")


def filtrate(dataset: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for item in dataset:
        line = json.dumps(item)
        if line not in seen:
            seen.add(line)
            result.append(item)
    return result


def mean(data: list[float]) -> float:
    return sum(data) / len(data)


def std(data: list[float]) -> float:
    data_mean = mean(data)

    result = sum([(item - data_mean) ** 2 for item in data]) / len(data)
    result = result ** 0.5

    return result


def LCB(data: list[float], N: list[int]) -> list[float]:
    sum_n = sum(N)
    beta = 1
    return [value - beta * (math.log(sum_n + 1) / (times + 1)) ** 0.5 for value, times in zip(data, N)]




def convert_to_sft(prompt_pairs: list[tuple[str, str]], system: Optional[str]):
    if system is None:
        system = ""
    
    result = []
    for instruction, output in prompt_pairs:
        result.append({
            "instruction": instruction,
            "input": "",
            "output": output,
            "system": system,
            "history": [],
        })

    return result


def convert_to_grpo(prompt, ground_truth, rollout=None):
    data = {
        "problem": prompt,
        "ground_truth": ground_truth,
    }

    if rollout is not None:
        data["rollout"] = json.dumps(rollout)

    return data


def is_win(node):
    rewards = sum(node['reward'])
    
    return rewards > 0

