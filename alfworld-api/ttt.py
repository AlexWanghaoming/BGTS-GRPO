import random

import requests
import json

BASE_URL = "http://127.0.0.1:8888"


def post(path, payload):
    r = requests.post(f"{BASE_URL}{path}", json=payload)
    r.raise_for_status()
    return r.json()


def get(path, params):
    r = requests.get(f"{BASE_URL}{path}", params=params)
    r.raise_for_status()
    return r.json()


def main():
    # 1️⃣ 定义环境路径
    env_path = 'pick_two_obj_and_place-Book-None-Bed-314/trial_T20190910_072531_402229/game.tw-pddl'
    
    # 2️⃣ reset
    # 自动 create，如果环境不存在
    reset_resp = post("/reset", {"env_path": env_path, "batch_size": 4})
    print("\n=== RESET ===")
    print(json.dumps(reset_resp, indent=2, ensure_ascii=False))

    # 3️⃣ 获取 observation
    obs = get("/observation", {"env_path": env_path})
    print("\n=== OBSERVATION ===")
    print(json.dumps(obs, indent=2, ensure_ascii=False))

    # 4️⃣ 获取可用 action
    # server returns list directly
    actions = get("/available_actions", {"env_path": env_path})
    # print("\n=== AVAILABLE ACTIONS ===")
    # for i, a in enumerate(actions[:10]):
    #     print(f"{i}: {a}")

    # 5️⃣ 随便执行一个合法 action（这里选第一个）
    if actions:
        actions = [random.choice(item) for item in actions]  # 随机选一个 action
        print("\n>>> STEP with action:", actions)

        step_resp = post("/step", {
            "env_path": env_path,
            "actions": actions
        })

        print("\n=== STEP RESULT ===")
        print(json.dumps(step_resp, indent=2, ensure_ascii=False))
    else:
        print("\n>>> NO ACTIONS AVAILABLE")


if __name__ == "__main__":
    main()
