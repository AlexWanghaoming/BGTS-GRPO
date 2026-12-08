"""Legacy local ALFWorld smoke test; the production client uses the HTTP API."""

import copy
import os
from pathlib import Path
import time

import yaml
import alfworld
import alfworld.agents.environment
from alfworld.agents.environment.alfred_tw_env import AlfredExpert, AlfredDemangler, AlfredExpertType
import textworld
import textworld.gym

current_dir = Path(__file__).resolve().parent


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

base_config_path = current_dir.parent.parent / "alfworld-api/configs/base_config.yaml"

with open(base_config_path, 'r') as reader:
    alf_config = yaml.safe_load(reader)

alfworld_data_path = os.environ.get("ALFWORLD_DATA")


# split = "train"
# env_paths = load_env_path(config=alf_config, split=split)
# print(len(env_paths))
# env_paths = type_balance(env_paths, 0, 40)


env_path = alfworld_data_path + '/json_2.1.1/train/pick_heat_then_place_in_recep-Apple-None-CounterTop-2/trial_T20190908_112534_364453/game.tw-pddl'


env = create_env_by_path(alf_config, env_path, batch_size=1)
start_time = time.time()
ob, info = env.reset()

print(f"Reset time: {time.time() - start_time}")
print(f"ob: \n{ob}")
print(f"info: \n{info}")

while True:
    action = input("Action:")

    observation, reward, done, info = env.step([action])
    print(observation)
