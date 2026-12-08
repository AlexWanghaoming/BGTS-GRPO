import os
import json
import pathlib
import re
import threading
from functools import partial
from typing import Optional
from .environment import SingleAlfredTWEnv
from .utils import load_config, process_ob
from collections import defaultdict
import multiprocessing

import traceback
import alfworld
import alfworld.agents.environment
import yaml
from alfworld.agents.environment.alfred_tw_env import AlfredExpert, AlfredDemangler, AlfredExpertType
import textworld
import textworld.gym


ALFWORLD_DATA = os.getenv('ALFWORLD_DATA', '~/.cache/alfworld')
print(f"Using ALFWORLD_DATA path: {ALFWORLD_DATA}")


def env_worker_process(input_queue, output_queue, config, data_path):
    try:
        os.environ["ALFWORLD_DATA"] = data_path

        # Re-import to ensure they are available in the new process context
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import AlfredExpert, AlfredDemangler, AlfredExpertType

        env = None

        while True:
            cmd, args = input_queue.get()

            if cmd == "stop":
                if env:
                    env.close()
                break

            try:
                if cmd == "create":
                    env_path, batch_size = args
                    print(f"Worker creating env: {env_path}")

                    # expert = AlfredExpert(expert_type=AlfredExpertType.PLANNER)
                    max_nb_steps_per_episode = config["dagger"]["training"]["max_nb_steps_per_episode"]
                    domain_randomization = config["env"]["domain_randomization"]
                    alfred_demangler_factory = partial(
                        AlfredDemangler,
                        shuffle=domain_randomization,
                    )

                    request_infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
                    env_id = textworld.gym.register_game(env_path, request_infos,
                                                        batch_size=batch_size,
                                                        asynchronous=False,
                                                        max_episode_steps=max_nb_steps_per_episode,
                                                        wrappers=[alfred_demangler_factory])

                    env = textworld.gym.make(env_id)
                    output_queue.put(("ok", {"id": env_path}))

                elif cmd == "reset":
                    if env is None:
                        raise Exception("Environment not initialized")

                    ob, info = env.reset()
                    output_queue.put(("ok", (ob, info)))

                elif cmd == "step":
                    if env is None:
                        raise Exception("Environment not initialized")

                    actions = args
                    ob, score, done, info = env.step(actions)
                    output_queue.put(("ok", (ob, score, done, info)))

            except Exception as e:
                traceback.print_exc()
                output_queue.put(("error", str(e)))

    except Exception as e:
        traceback.print_exc()
        # If the worker crashes completely, we might need to handle it,
        # but usually the main process will just hang on queue.get().
        # We can put an error, but if the loop crashed...
        pass



def load_env_path(config, split) -> list[str]:
    # 读取相应的数据集

    env = getattr(alfworld.agents.environment, config["env"]["type"])(config, train_eval=split)
    env = env.init_env(batch_size=1)

    env_path = env.gamefiles

    env_path.sort()

    return env_path



def load_fast_env_path(config, split) -> list[str]:
    # 读取去除了最慢环境的训练集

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
    # 读取最慢的环境，由环境的初始化时间进行定义

    current_dir = pathlib.Path(__file__).parent.resolve()
    path = current_dir / "slowest-355-env-paths.json"
    with open(path, 'r') as f:
        data = json.load(f)

    return data


class ALFWorld_Wrapper:
    def __init__(self, **kwargs):
        # load data_path
        self.data_path = kwargs.get("data_path", None)
        if self.data_path is None:
            raise Exception("missing parameter data_path")
        os.environ["ALFWORLD_DATA"] = self.data_path

        # load config for alfworld benchmark
        self.config_path = kwargs.get("config_path", None)
        if self.config_path is None:
            raise Exception("missing parameter config_path")
        self.config = load_config(self.config_path)

        self.env = {}  # dict[str, env_item] (unused now, replaced by workers)
        self.workers = {} # dict[str, (process, input_queue, output_queue)]
        self.info = {}  # dict[str, env_info]
        self.games = []  # list[game_file]
        self._lock = threading.Lock() # Protects self.workers map
        self.max_workers = 64 # Limit number of concurrent workers to prevent FD exhaustion

        self.train_paths = load_fast_env_path(self.config, "train")
        self.test_paths = load_env_path(self.config, "eval_out_of_distribution")

        train_games_root = os.path.join(
            os.environ["ALFWORLD_DATA"], "json_2.1.1", "train"
        )
        test_games_root = os.path.join(
            os.environ["ALFWORLD_DATA"], "json_2.1.1", "valid_train"
        )

        train_mapping_file = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "configs",
            "mappings_train.json",
        )
        test_mapping_file = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "configs",
            "mappings_test.json",
        )

        with open(train_mapping_file, "r") as f:
            mappings = json.load(f)
            for mapping in mappings:
                self.games.append(
                    os.path.join(
                        train_games_root,
                        mapping["task_type"],
                        mapping["task_id"],
                        "game.tw-pddl",
                    )
                )

        with open(test_mapping_file, "r") as f:
            mappings = json.load(f)
            for mapping in mappings:
                self.games.append(
                    os.path.join(
                        test_games_root,
                        mapping["task_type"],
                        mapping["task_id"],
                        "game.tw-pddl",
                    )
                )


    def create(self, env_path, batch_size):
        # Extract relative path (task_type/task_id/game_file) if absolute path is provided
        # e.g. /.../train/pick_.../trial_.../game.tw-pddl -> pick_.../trial_.../game.tw-pddl
        key = env_path

        with self._lock:
            if key in self.workers:
                return {"id": key}

            # Check for worker limit and cleanup if needed (LRU-ish: remove first key)
            if len(self.workers) >= self.max_workers:
                print(f"Worker limit reached ({self.max_workers}), closing oldest worker...")
                # self.workers is ordered by insertion in Python 3.7+
                oldest_key = next(iter(self.workers))
                self.close(oldest_key)

            # # todo: check the logic
            # if os.path.isabs(env_path):
            #     parts = env_path.split(os.path.sep)
            #     if len(parts) >= 3:
            #         # Check for known split points
            #         split_points = ["train", "valid_train", "valid_seen", "valid_unseen"]
            #         split_idx = -1
            #         for i, part in enumerate(parts):
            #             if part in split_points:
            #                 split_idx = i
            #                 break

            #         if split_idx != -1 and split_idx + 1 < len(parts):
            #             env_path = os.path.join(*parts[split_idx+1:])
            #         else:
            #             # Fallback: take last 3 components
            #             env_path = os.path.join(*parts[-3:])

            # # Use configured data path instead of hardcoded path
            # # Default to train set if not specified in path logic above
            # base_dir = os.path.join(self.data_path, "json_2.1.1", "train")
            # env_path = os.path.join(base_dir, env_path)

            # todo: check the logic
            if os.path.isabs(env_path):
                parts = env_path.split(os.path.sep)
                if len(parts) >= 3:
                    # Check for known split points
                    split_points = ["train", "valid_train", "valid_seen", "valid_unseen"]
                    split_idx = -1
                    for i, part in enumerate(parts):
                        if part in split_points:
                            split_idx = i
                            break

                    if split_idx != -1:
                        # 修改点 1: 从数据集类别处开始截取 (包含类别文件夹)
                        # 原逻辑: parts[split_idx+1:] 会导致类别信息丢失
                        env_path = os.path.join(*parts[split_idx:])
                    else:
                        # Fallback: 如果没找到类别，默认使用 train，并取最后两部分 (scene/file)
                        # 避免与 base_dir 中的 json_2.1.1 重复
                        env_path = os.path.join("train", *parts[-2:])

            # 修改点 2: base_dir 不再硬编码 "train"，由 env_path 中的类别决定
            # 原逻辑: os.path.join(self.data_path, "json_2.1.1", "train")
            base_dir = os.path.join(self.data_path, "json_2.1.1")
            env_path = os.path.join(base_dir, env_path)

            # Create worker
            input_queue = multiprocessing.Queue()
            output_queue = multiprocessing.Queue()

            p = multiprocessing.Process(target=env_worker_process,
                                      args=(input_queue, output_queue, self.config, self.data_path))


            p.daemon = True

            p.start()

            # Send create command
            input_queue.put(("create", (env_path, batch_size)))

            # Wait for creation result
            status, result = output_queue.get()

            if status == "error":
                # Clean up if failed
                p.terminate()
                raise Exception(result)

            self.workers[key] = (p, input_queue, output_queue)
            self.info[key] = {"done": False, "reward": 0, "deleted": False, "batch_size": batch_size}

            payload = {"id": key}
            return payload

    # def create(self):
    #     try:
    #         # TODO extend to other kinds of environments
    #         with self._lock:
    #             idx = self._max_id
    #             self._max_id += 1
    #         self.env[idx] = SingleAlfredTWEnv(self.config)
    #         self.info[idx] = {"done": False, "reward": 0, "deleted": False}
    #         print(f"-------Env {idx} created--------")
    #         self.ls.append(idx)
    #         payload = {"id": idx}
    #     except Exception as e:
    #         payload = {"error": f"{e}"}
    #     return payload


    def __del__(self):
        for key in list(self.workers.keys()):
            self.close(key)
            print(f"-------Env {key} closed--------")

    def close(self, env_path: str):
        if env_path in self.workers:
            p, input_queue, output_queue = self.workers[env_path]

            # 1. Try graceful shutdown
            try:
                # Use timeout to prevent blocking if queue is full
                input_queue.put(("stop", None), timeout=0.1)
            except Exception:
                pass

            # 2. Wait for process to exit
            p.join(timeout=0.5)

            # 3. Force kill if still alive
            if p.is_alive():
                # print(f"Terminating worker for {env_path}")
                p.terminate()
                p.join(timeout=0.1)

            # 4. Cleanup queues
            # cancel_join_thread is essential to prevent blocking on buffer flush
            # if the process died before reading everything.
            try:
                input_queue.cancel_join_thread()
                input_queue.close()
            except Exception:
                pass

            try:
                output_queue.cancel_join_thread()
                output_queue.close()
            except Exception:
                pass

            del self.workers[env_path]
            if env_path in self.info:
                del self.info[env_path]
            return True
        return False

    def step(self, env_path: str, actions: list[str]):
        try:
            self._check_env(env_path)

            # Send step command
            _, input_queue, output_queue = self.workers[env_path]
            input_queue.put(("step", actions))

            # Wait for result
            status, result = output_queue.get()

            if status == "error":
                raise Exception(result)

            ob, score, done, info = result

            # don't process ob here, just return raw result
            # ob, reward, done = process_ob(ob[0]), float(info["won"][0]), done[0]
            available_actions = info.get("admissible_commands", [[]])

            payload = {
                "observation": ob,
                "score": score,
                # "reward": reward,
                "available_actions": available_actions,
                "done": done,
                "info": info,
            }
            self.info[env_path].update(payload)
        except Exception as e:
            payload = {"error": f"{e}"}
            print("Error env_path: ", env_path)
            print(payload)

        return payload


    def reset(self, env_path: str, batch_size: int = 1, game: Optional[int] = None, world_type: Optional[str] = None):
        try:
            # We don't need a lock here anymore because each env has its own process
            # But we might need to lock create() if multiple threads call reset simultaneously for same NEW env
            # However, create() is locked internally.

            if env_path in self.workers:
                # If worker exists but process is dead, clean it up
                p, _, _ = self.workers[env_path]
                if not p.is_alive():
                    print(f"Worker for {env_path} is dead, cleaning up...")
                    self.close(env_path)

                if batch_size != self.info[env_path]["batch_size"]:
                    print(f"Batch size mismatch for {env_path}, expected {self.info[env_path]['batch_size']}, got {batch_size}. Recreating worker...")
                    self.close(env_path)

            if env_path not in self.workers:
                self.create(env_path, batch_size)
            self._check_env(env_path, True)

            # Send reset command
            _, input_queue, output_queue = self.workers[env_path]
            input_queue.put(("reset", None))

            # Wait for result
            status, result = output_queue.get()

            if status == "error":
                raise Exception(result)

            ob, info = result

            # # Handle batched observation (batch_size=1)
            # ob_str = ob[0] if isinstance(ob, (list, tuple)) else ob

            # # Clean up observation (remove welcome message if present)
            # if "\n\n" in ob_str:
            #     ob_clean = "\n".join(ob_str.split("\n\n")[1:])
            # else:
            #     ob_clean = ob_str

            available_actions = info.get("admissible_commands", [[]])

            task_type = "unknown"
            if "extra.gamefile" in info:
                gamefile = info["extra.gamefile"][0]
                if isinstance(gamefile, str):
                    task_type = "/".join(gamefile.split("/")[-3:-1])
                else:
                    task_type = str(gamefile)

            payload = {
                "id": env_path,
                "observation": ob,
                "available_actions": available_actions,
                "info": info,
                "task_type": task_type,
            }

            self.info[env_path].update({
                "observation": ob,
                "available_actions": available_actions,
                "info": info,
                "done": [False] * batch_size,
                "reward": [0] * batch_size,
            })
        except Exception as e:
            traceback.print_exc()
            payload = {"error": str(e)}
        return payload

    def get_observation(self, env_path: str):
        try:
            self._check_env(env_path)
            return self.info[env_path]["observation"]
        except Exception as e:
            return {"error": str(e)}

    def get_available_actions(self, env_path: str):
        try:
            self._check_env(env_path)
            return self.info[env_path]["available_actions"]
        except Exception as e:
            return {"error": str(e)}

    def get_detailed_info(self, env_path: str):
        try:
            self._check_env(env_path)
            return self.info[env_path]
        except Exception as e:
            return {"error": str(e)}

    def get_env_path(self, env_split: str):
        if env_split == "train":
            return self.train_paths
        elif env_split == "test":
            return self.test_paths
        else:
            return list()

    def _check_env(self, env_path: str, is_reset: bool = False):
        if env_path not in self.info:
            raise NameError(f"The env_path {env_path} is not valid.")
        if self.info[env_path]["deleted"]:
            raise NameError(f"The task with environment {env_path} has been deleted.")
        if not is_reset and all(self.info[env_path]["done"]):
            print("is reset", is_reset)
            print("done", self.info[env_path]["done"])
            raise NameError(f"The task with environment {env_path} has finished.")


# os.environ["ALFWORLD_DATA"] = os.path.expanduser("~/.cache/alfworld")
server = ALFWorld_Wrapper(
    data_path=os.environ["ALFWORLD_DATA"],
    config_path=os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "configs", "base_config.yaml"
    ),
)