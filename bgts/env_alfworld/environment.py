import json
import os
import random
import re
from collections import defaultdict
from typing import Any, Optional
import requests

from ..core_algos import BaseEnv, Node


PREFIXES = {
    'pick_and_place': 'put',
    'pick_clean_then_place': 'clean',
    'pick_heat_then_place': 'heat',
    'pick_cool_then_place': 'cool',
    'look_at_obj': 'examine',
    'pick_two_obj': 'puttwo'
}

BASE_URL = os.environ.get("ALFWORLD_API_URL", "http://127.0.0.1:36001").rstrip("/")


def post(path, payload):
    r = requests.post(f"{BASE_URL}{path}", json=payload)
    r.raise_for_status()
    resp = r.json()
    if "error" in resp:
        raise RuntimeError(f"ALFWorld API error on {path}: {resp['error']}")
    return resp


def get(path, params):
    r = requests.get(f"{BASE_URL}{path}", params=params)
    r.raise_for_status()
    resp = r.json()
    if isinstance(resp, dict) and "error" in resp:
        raise RuntimeError(f"ALFWorld API error on {path}: {resp['error']}")
    return resp

class AlfWorldEnv(BaseEnv):
    """HTTP-backed ALFWorld environment."""
    def __init__(self, env_path, batch_size=1):
        super().__init__(env_path, batch_size)

    @staticmethod
    def process_ob(ob: str) -> str:
        if ob.startswith('You arrive at loc '):
            ob = ob[ob.find('. ') + 2:]
        return ob   

    def step(self, actions: list[str]) -> tuple[list[str], list[float], list[bool]]:
        step_response = post(
            "/step",
            {
                "env_path": self.env_path,
                "actions": actions,
            }
        )

        observation, score, done, info = step_response["observation"], step_response["score"], step_response["done"], step_response["info"]
        observation, reward, done = [self.process_ob(item) for item in observation], info['won'], list(done)

        return observation, reward, done

    def reset(self) -> tuple[list[str], dict]:
        
        reset_response = post("/reset", {"env_path": self.env_path, "batch_size": self.batch_size})
        
        ob, info = reset_response["observation"], reset_response["info"]
        ob = ['\n'.join(item.split('\n\n')[1:]) for item in ob]
        return ob, info

    def get_state(self, index=0) -> None:

        return None

    def set_states(self, states: list[Any]) -> None:
        
        raise NotImplementedError

    def close(self) -> None:
        post("/close", {"env_path": self.env_path})



class ALFNode(Node):
    def __init__(self, parent: Optional[Node], max_expand: int, env_id: Optional[str] = None):
        super().__init__(parent, max_expand, env_id)

        if self.parent is not None:
            self.ob = self.parent.ob
            self.name = self.parent.name
        else:
            env = AlfWorldEnv(env_path=self.env_id)
            ob, info = env.reset()
            self.ob = ob[0]
            self.name = '/'.join(self.env_id.split('/')[-3:-1])
            env.close()
        

    def create_env(self, batch_size: int = 1) -> AlfWorldEnv:

        env = AlfWorldEnv(env_path=self.env_id, batch_size=batch_size)

        return env

    

def load_jsonl(path):
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))

    return data


def load_alfworld_env_path(data_split, env_num, save_path, restart=False):
    if data_split == "train":
        env_num = min(env_num, 3551)
        env_paths = get("/env_path", {"env_split": "train"})
        
        env_paths = type_balance(env_paths, None, env_num)
    elif data_split == "test":
        env_num = min(env_num, 134)
        env_paths = get("/env_path", {"env_split": "test"})
    else:
        raise ValueError("run mode must be one of train, test")

    if env_num >= 0:
        env_paths = env_paths[:env_num]

    if restart and os.path.isfile(save_path):

        data = load_jsonl(save_path)

        seen_names = set()
        for item in data:
            seen_names.add(extract_name(item["path"]))

        env_paths = [path for path in env_paths if extract_name(path) not in seen_names]

    print(f"we have {len(env_paths)} paths")
    random.shuffle(env_paths)

    return env_paths


def extract_name(path):
    # 正则表达式：匹配 train/ 之后、/game.tw-pddl 之前的部分

    match = re.search(r'train/(.*?)/game\.tw-pddl', path)
    if match:
        return match.group(1)
    else:
        return path


def type_balance(env_paths, exist_name=None, num=float('inf')):
    if num <= 0:
        return []
    if exist_name is None:
        exist_name = []

    num -= len(exist_name)

    def get_category(name):
        for k, v in PREFIXES.items():
            if name.startswith(k):
                return v
        return None

    # 第一步：过滤掉已存在的路径，并按类别分组
    type_counter = defaultdict(list)
    for path in env_paths:
        name = extract_name(path)
        if name in exist_name:
            continue  # 跳过已选中的路径
        cat = get_category(name)
        if cat is not None:
            type_counter[cat].append(path)

    categories = list(type_counter.keys())
    if not categories:
        return []

    # 第二步：统计 exist_name 中各类型的数量（用于均衡）
    exist_type_count = defaultdict(int)
    for name in exist_name:
        cat = get_category(name)
        if cat is not None:
            exist_type_count[cat] += 1

    # 第三步：初始化迭代器和当前总数
    iters = {cat: iter(type_counter[cat]) for cat in categories}
    current_total = {cat: exist_type_count[cat] for cat in categories}
    available_cats = set(categories)

    result = []
    while len(result) < num and available_cats:
        # 按当前总数量（exist + 已选入 result）升序排序，优先选少的
        sorted_cats = sorted(available_cats, key=lambda c: (current_total[c], c))
        added = False
        for cat in sorted_cats:
            try:
                item = next(iters[cat])
                result.append(item)
                current_total[cat] += 1
                added = True
                if len(result) >= num:
                    return result
                break  # 每轮只取一个，保证公平
            except StopIteration:
                available_cats.discard(cat)
        if not added:
            break

    return result


def get_type(task):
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
        raise ValueError("No such type")


if __name__ == "__main__":

    # Training with 3551 games
    #
    # puttwo: 813
    # clean: 649
    # put: 789
    # heat: 459
    # cool: 533
    # examine: 308
    #
    # min_task_count: 308

    pass
