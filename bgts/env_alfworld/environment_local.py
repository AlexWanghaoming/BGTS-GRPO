import json
import os
import pathlib
import random
import re
from collections import defaultdict
from typing import Any, Optional

import alfworld
import alfworld.agents.environment
from alfworld.agents.environment.alfred_tw_env import AlfredExpert, AlfredDemangler, AlfredExpertType
import textworld
import textworld.gym

from ..core_algos import BaseEnv, Node

current_dir = pathlib.Path(__file__).parent.resolve()

PREFIXES = {
    'pick_and_place': 'put',
    'pick_clean_then_place': 'clean',
    'pick_heat_then_place': 'heat',
    'pick_cool_then_place': 'cool',
    'look_at_obj': 'examine',
    'pick_two_obj': 'puttwo'
}

class AlfWorldEnv(BaseEnv):
    """
    local alfworld env
    """
    def __init__(self, config, env_path, batch_size=1):
        self.config = config
        self.env_path = env_path
        self.batch_size = batch_size

        self.env = create_env_by_path(config=config, env_path=env_path, batch_size=batch_size)

    @staticmethod
    def process_ob(ob: str) -> str:
        if ob.startswith('You arrive at loc '):
            ob = ob[ob.find('. ') + 2:]
        return ob   

    def step(self, actions: list[str]) -> tuple[list[str], list[float], list[bool]]:

        observation, reward, done, info = self.env.step(actions)
        # observation, reward, done = process_ob(observation[0]), info['won'][0], done[0]
        observation, reward, done = [self.process_ob(item) for item in observation], info['won'], list(done)

        return observation, reward, done

    def reset(self) -> tuple[list[str], dict]:
        ob, info = self.env.reset()
        ob = ['\n'.join(item.split('\n\n')[1:]) for item in ob]
        return ob, info

    def get_state(self, index=0) -> None:

        return None

    def set_states(self, states: list[Any]) -> None:
        
        raise NotImplementedError

    def close(self) -> None:
        self.env.close()



class ALFNode(Node):
    def __init__(self, config: dict, parent: "ALFNode", max_expand: int, env_id: Optional[str] = None):
        super().__init__(parent, max_expand, env_id)
        self.config: dict = config

        if self.parent is not None:
            self.ob = self.parent.ob
            self.name = self.parent.name
        else:
            # self.env_id is not None and self.config is not None
            
            env = AlfWorldEnv(config=self.config, env_path=self.env_id)
            ob, info = env.reset()
            self.ob = ob[0]
            self.name = '/'.join(self.env_id.split('/')[-3:-1])
        

    def create_env(self, batch_size: int = 1) -> AlfWorldEnv:

        env = AlfWorldEnv(config=self.config, env_path=self.env_id, batch_size=batch_size)

        return env

    

def load_jsonl(path):
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))

    return data


def load_alfworld_env_path(alf_config, data_split, env_num, save_path, restart=False):
    if data_split == "train":
        env_num = min(env_num, 3551)
        # data = load_jsonl(save_path)

        # seen_names = set()
        # for item in data:
        #     seen_names.add(extract_name(item["path"]))

        env_paths = load_fast_env_path(config=alf_config, split=data_split)
        # env_paths = load_env_path(config=alf_config, split=data_split)

        env_paths = type_balance(env_paths, None, env_num)
    elif data_split == "test":
        env_num = min(env_num, 134)
        data_split = "eval_out_of_distribution"
        # raise NotImplementedError
        env_paths = load_env_path(config=alf_config, split=data_split)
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


def create_env_by_path(config, env_path, batch_size=1):
    # drop expert to save time

    max_nb_steps_per_episode = config["dagger"]["training"]["max_nb_steps_per_episode"]
    domain_randomization = config["env"]["domain_randomization"]
    alfred_demangler = AlfredDemangler(shuffle=domain_randomization)

    # register a new Gym environment.
    request_infos = textworld.EnvInfos(won=True)
    env_id = textworld.gym.register_game(env_path, request_infos,
                                         batch_size=batch_size,
                                         asynchronous=True,
                                         max_episode_steps=max_nb_steps_per_episode,
                                         wrappers=[alfred_demangler])

    env = textworld.gym.make(env_id)

    return env


def load_env_path(config, split) -> list[str]:
    env = getattr(alfworld.agents.environment, config["env"]["type"])(config, train_eval=split)
    env = env.init_env(batch_size=1)

    env_path = env.gamefiles

    env_path.sort()

    return env_path


def load_fast_env_path(config, split) -> list[str]:
    assert split == "train", "fast env only support train split."

    slow_env_paths = load_slowest_env()
    slow_env_paths = set(slow_env_paths)

    env_paths = load_env_path(config, split)

    result = []
    for path in env_paths:
        if extract_name(path) not in slow_env_paths:
            result.append(path)

    return result


def extract_name(path):
    # 正则表达式：匹配 train/ 之后、/game.tw-pddl 之前的部分

    match = re.search(r'train/(.*?)/game\.tw-pddl', path)
    if match:
        return match.group(1)
    else:
        return path


def load_slowest_env():
    path = current_dir / "slowest-355-env-paths.json"
    with open(path, 'r') as f:
        data = json.load(f)

    return data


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
    