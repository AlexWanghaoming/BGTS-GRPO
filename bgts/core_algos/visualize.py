import json
import random


from collections import defaultdict, deque
import networkx as nx
import matplotlib.pyplot as plt
from networkx.drawing.nx_pydot import graphviz_layout

def load_jsonl(path):
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))

    return data

def save_as_json(data, path):
    with open(path, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def save_as_jsonl(data, path):
    with open(path, 'w') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

# def sample_example(data):
#     random.shuffle(data)
#     for item in data:
#         if not any([reward >= 1 for reward in item["node"][0]["reward"]]):
#             continue

#         hash_map = {}
#         best_node = None
#         for node in item["node"]:
#             hash_map[node["id"]] = node
#             if best_node is None and node["terminal"] and node["reward"][0] == 1.0:
#                 best_node = node

#         qa = []
#         node = best_node
#         while node["parent_id"]:
#             qa.append([node["response"], node["execute_result"]])
#             node = hash_map[node["parent_id"]]

#         qa.reverse()
#         history = dict(ob=node["ob"], qa=qa)

#         prompt = WebShopPrompt(history=history)
#         if "click[Back to Search]" in str(prompt):
#             print(str(prompt))
#             break


def filtrate(data):
    result = []
    exist_path = set()
    for item in data:
        if item["path"] not in exist_path:
            result.append(item)
            exist_path.add(item["path"])

    return result


def select_test_data(data):
    result = []
    for item in data:
        if int(item["path"][len("fixed_"):]) < 500:
            result.append(item)

    return result


def add_node_edges(G, data):
    queue = deque()
    queue.append(1)
    while queue:
        node_id = queue.popleft()
        for child_id in data[node_id]["children_ids"]:
            G.add_edge(node_id, child_id)
            queue.append(child_id)

def visualize_tree(data):
    """可视化整棵树，以root为根节点"""
    G = nx.DiGraph()  # 创建一个有向图对象

    # 添加节点和边
    add_node_edges(G, data)

    # 绘制图形
    # pos = nx.spring_layout(G)  # 定义布局
    pos = graphviz_layout(G, prog='dot')
    plt.figure(figsize=(20, 14))  # 设置图像大小
    nx.draw(G, pos, with_labels=True, node_size=200, node_color="skyblue", font_size=10, font_weight="bold",
            arrows=True)
    plt.show()


def preprocess_data(data):
    processed_data = dict()
    for item in data["node"]:
        processed_data[item['id']] = item
    return processed_data


def check_trail(data):
    data = preprocess_data(data)
    node_id = 1
    trail = [data[node_id]["ob"]]
    while data[node_id]["children_ids"]:
        node_id = data[node_id]["children_ids"][0]
        trail.append(data[node_id]["response"])
        trail.append(data[node_id]["execute_result"])

    return trail


def get_data_by_path(data, path):
    sample_data = None
    for item in data:
        if item["path"] == path:
            sample_data = item
            break

    return sample_data


def get_trail_by_termination_node(sample_data, index):

    sample_data = preprocess_data(sample_data)
    result = []
    while index is not None:
        node = sample_data[index]
        result.append((node["response"], node["execute_result"]))
        index = node["parent_id"]

    result.reverse()

    return result



def load_data():
    # path = "base_run_logs_Qwen2.5_72B/trial_0.log"
    # path = 'mcts2_data/Webshop-MctsNode-0-500-max1-sft-16736.jsonl'
    # path = 'mcts0_data/Webshop-MctsNode-1500-4500-max12.jsonl'
    # path = 'mcts2_data/Webshop-MctsNode-1500-4500-max50.jsonl'

    # path = 'Qwen3-series/mcts0/Webshop-Trail-1500-2000-max12.jsonl'
    # path = 'Qwen2.5-series/mcts1_data/Webshop-MctsNode-1500-4500-max50.jsonl'
    # path = 'Qwen2.5-series/mcts1_data/Webshop-MctsNode-0-1500-max1.jsonl'
    # path = 'Qwen2.5-series/mcts0_data/Webshop-MctsNode-0-500-max12.jsonl'
    # path = 'Qwen2.5-series/mcts2_data/Webshop-MctsNode-0-500-max1-sft1-rl-0.2.jsonl'
    # path = 'Qwen2.5-series/mcts2_data_beta/Webshop-MctsNode-0-500-max1.jsonl'

    "-grpo-0.05-format"

    # path = 'Qwen2.5-series/beam_search1_data/Webshop-BSNode-1500-2500-BestScore-W3-N4.jsonl'
    # path = "Qwen2.5-series/beam_search1_data/Webshop-MctsNode-0-500-max1_model-bs1-w3-n4-0.05-tem0.jsonl"
    # path = 'Webshop-BSNode-1500-2500-BestScore-W2-N4.jsonl'


    # path = 'Webshop-MctsNode-1500-2000-max50.jsonl'
    # path = 'Webshop-MctsNode-0-1500-max1.jsonl'/
    # path = 'Webshop-MctsNode-0-500-max16-grpo.jsonl'

    # path = "Webshop-MctsNode-0-500-max1_model-bs1-w3-n4-0.05-tem0.jsonl"
    # path = 'webshop_runs/Webshop-MctsNode-0-500-max1_qwen3-max-2.jsonl'

    # path = "Webshop-MctsNode-1500-4500-max12-llama-70b.jsonl"

    # path = "alfworld_runs/Alfworld-BSNode-1002-BestScore-W2-N4.jsonl"

    # path = "datas/webshop-mcts-test-500-qwen3-max-simple_1000_ob_3_prompt-limit.jsonl"
    # path = "datas/webshop-beam_search-train-1000-Qwen2.5-1.5B-Chat-sft-qwen3-max-3000-sample-low-score-bs1.jsonl"
    # path = "datas/webshop-beam_search-train-10-Qwen2.5-1.5B-Chat-sft-qwen3-max-3000-sample-low-score-bs1.jsonl"
    # path = "datas/webshop-mcts-test-500-Llama3-1B-Chat-sft-qwen3-max-3000-sample-low-score.jsonl"
    # path = "datas/webshop-mcts-test-500-Qwen2.5-1.5B-Chat-sft-qwen3-max-3000-sample-low-score.jsonl"
    # path = "datas/webshop-beam_search-train-1000-Llama3-1B-Chat-sft-qwen3-max-3000-sample-low-score-bs1.jsonl"
    # path = "datas/webshop-mcts-train-1000-Qwen2.5-1.5B-Chat-sft-qwen3-max-3000-sample-low-score-bs1.jsonl"

    # path = "./datas/alfworld-mcts-test-134-Llama3-1B-Chat-sft-qwen3-max-3400.jsonl"
    # path = "./datas/alfworld-mcts-test-134-Qwen2.5-1.5B-Chat-sft-qwen3-max-3400.jsonl"
    # path = "./datas/alfworld-mcts-test-134-Qwen2.5-1.5B-Chat-sft-qwen3-max-3400-fixbug.jsonl"
    # path = "./datas/alfworld-beam_search-train-1000-Qwen2.5-1.5B-Chat-sft-qwen3-max-3400-fixbug.jsonl"
    # path = "./datas/alfworld-beam_search-train-1000-Llama3-1B-Chat-sft-qwen3-max-3400-fixbug.jsonl"
    # path = "./datas/alfworld-beam_search-train-2000-Qwen2.5-1.5B-Chat-sft-qwen3-max-3400-bs1.jsonl"
    # path = "./datas/alfworld-beam_search-train-1000-Qwen2.5-1.5B-Chat-sft-qwen3-max-3400-bs1-fast.jsonl"
    # path = "./datas/alfworld-mcts-test-134-Qwen2.5-1.5B-Chat-sft-qwen3-max-3400-bs1-fastest2000-1000-4557.jsonl"
    # path = "alfworld_runs/test-1.5b-concat.jsonl"

    path = "./datas/alfworld-beam_search-train-1-Qwen2.5-1.5B-Chat-test.jsonl"
    
    data = load_jsonl(path)

    return data



def reward_distribution(rewards):
    rewards.sort()
    index = 0
    for i in range(10):
        while rewards[index] < (i / 10) and index < (len(rewards) - 1):
            index += 1
        print(f"reward threshold: {i / 10}, index: {index}")


if __name__ == "__main__":

    data = load_data()

    # sample_example(data)


    # data.sort(key=lambda x: int(x["path"][len("fixed_"):]))
    # data = data[950:]

    # print(data[0]["path"])
    # for index, item in enumerate(data):
    #
    #     if item["path"] != f"fixed_{index + 2800}":
    #         print(index)
    #         break

    # for item in data:
    #     if "pick_clean_then_place_in_recep-Apple-None-DiningTable-19/trial_T20190907_230021_185388/game.tw-pddl" in item["path"]:
    #         print()

    # data = filtrate(data)
    # data = select_test_data(data)

    print("\n\n".join(check_trail(data[0])))
    print(data[0]["path"])


    # data = [item["node"] for item in data]

    print(f"数据总数：{len(data)}")
    # print(data[0])

    num_rollout = sum(len(item["node"][0]["reward"]) for item in data)
    print(f'rollout总数：{num_rollout}, 平均每环境rollout次数：{num_rollout / len(data)}')

    # print(sum([item["score"] for item in data[:100]]))

    # print(sum([1 if item["node"][0]["reward"][0] >= 1 else 0 for item in data[:]]))
    # print(sum([item["node"][0]["reward"][0] for item in data[:]]))




    # rollout范围
    k = 1
    # 完全成功任务数
    print(sum([1 if any([reward >= 1 for reward in item["node"][0]["reward"][:k]]) else 0 for item in data[:]]))

    # 最好结果和
    print(sum([max(item["node"][0]["reward"][:k]) for item in data[:]]))

    # 平均结果和
    avg_rewards = [sum(item["node"][0]["reward"][:k]) / min(k, len(item["node"][0]["reward"])) for item in data[:]]
    print(sum(avg_rewards))

    # 完全失败任务数
    print(sum([1 if sum(item["node"][0]["reward"][:k]) == 0 else 0 for item in data[:]]))

    # print(sum([1 if len(item["node"]) >= 40 else 0 for item in data[:]]))

    print(sum([1 if len(check_trail(item)) >= 31 else 0 for item in data[:]]))

    # reward_distribution(avg_rewards)

    # max_success_steps = 0
    # tmp_reward = 0
    # for item in data:
    #     # for reward, steps in zip(item["node"][0]["reward"], item["node"][0]["step_cost"]):
    #     #     if reward > 0:
    #     #         if steps > max_success_steps:
    #     #             max_success_steps = steps
    #     #             tmp_reward = reward
    #     #             if max_success_steps == 50:
    #     #                 print()
    #     for node in item["node"]:
    #         if node["q_value"] > 0:
    #             if node["depth"] > max_success_steps:
    #                 max_success_steps = node["depth"]
    #                 tmp_reward = node["q_value"]
    #                 if max_success_steps == 50:
    #                     print()
    #
    #
    # print(max_success_steps, tmp_reward)



    # success_rate = []
    # avg_best_score = []
    # for k in range(1, 51):
    #     success_count = sum([1 if any([reward >= 1 for reward in item["node"][0]["reward"][:k]]) else 0 for item in data[:]])
    #     sum_best_score = sum([max(item["node"][0]["reward"][:k]) for item in data[:]])
    #
    #     success_rate.append(success_count / len(data))
    #     avg_best_score.append(sum_best_score / len(data))
    #
    # print(success_rate)
    # print(avg_best_score)




    sample_data = data[0]
    # sample_data = get_data_by_path(data, "fixed_1600")
    # print(len(sample_data["node"][0]["reward"]))

    # result = get_trail_by_termination_node(sample_data, index=1038)
    # for item in result:
    #     print(item)

    # sample_data = preprocess_data(sample_data)
    # visualize_tree(sample_data)










