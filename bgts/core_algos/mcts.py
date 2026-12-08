from __future__ import annotations

import random
import math
from copy import deepcopy
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM

from .configs import Config, get_env_functions
from .base import Node
from .llm_api import get_completion, get_batch_completion


class MCTS:

    def __init__(self, config: Config, engine: Optional[LLM]=None):
        self.config = config
        self.engine = engine
        self.Prompt, self.TreeNode, self.error_ob = get_env_functions(self.config)

    def ucb_selection(self, node: Node, exploration_weight: float=1.4) -> Node:
        log_n = math.log(node.visits) if node.visits > 0 else 0
        child_values = [n.q_value / n.visits + exploration_weight * math.sqrt(log_n / n.visits) for n in node.children]
        max_eval = max(child_values)
        # 找出所有拥有最大评估值的children
        best_children = [node.children[index] for index in range(len(child_values)) if child_values[index] == max_eval]

        return random.choice(best_children)

    def select(self, node: Node) -> Node:
        while node.fully_expanded() and not node.is_terminal():
            node = self.ucb_selection(node)
        return node

    def expand(self, node: Node) -> Optional[Node]:
        max_child = self.config.algo.max_child
        use_fewshot = self.config.algo.use_fewshot

        candidate = set([item.response for item in node.children])
        task = node.ob
        history = node.history()
        prompt = str(self.Prompt(env_path=node.env_id, task=task, history=history, few_shot=use_fewshot))

        max_retry = max_child * 3
        for _ in range(max_retry):
            response = get_completion(
                prompt=prompt,
                model_config=self.config.model,
                engine=self.engine,
            ).strip()

            if response not in candidate:
                break
        else:
            node.close_expand()
            return None

        action = self.Prompt.extract_action(response)
        child_node = self.TreeNode(parent=node, max_expand=max_child)
        child_node.action = action
        child_node.response = response
        return child_node

    def prepare_env(self, nodes: list[Node]):
        assert all(node.depth == nodes[0].depth for node in nodes), "All nodes must be at the same depth."
        assert all(node.env_id == nodes[0].env_id for node in nodes), "All nodes must have the same env_id."

        use_fewshot = self.config.algo.use_fewshot
        batch_size = len(nodes)
        action_histories = []
        node_prompts = []
        states = []
        for node in nodes:
            assert node.parent is not None, "Node must have a parent to prepare env."

            task = node.ob
            history = node.parent.history()
            prompt = self.Prompt(env_path=node.env_id, task=task, history=history, few_shot=use_fewshot)

            action_histories.append(node.parent.action_history())
            node_prompts.append(prompt)
            # Each branch must own its snapshot, including siblings sharing a parent.
            states.append(deepcopy(node.parent.state))

        env = nodes[0].create_env(batch_size=batch_size)
        replay_done = [False] * batch_size

        try:
            if all(state is not None for state in states):
                env.set_states(states)
            else:
                env.reset()
                for action_history in zip(*action_histories):
                    if all(replay_done):
                        break
                    actions = [
                        action if not replay_done[i] else "look"
                        for i, action in enumerate(action_history)
                    ]
                    try:
                        _, _, dones = env.step(actions)
                    except RuntimeError as error:
                        if "has finished" not in str(error):
                            raise
                        replay_done = [True] * batch_size
                        break
                    replay_done = [
                        was_done or is_done
                        for was_done, is_done in zip(replay_done, dones)
                    ]
        except BaseException:
            env.close()
            raise

        return env, node_prompts, replay_done

    def simulate(self, nodes: list[Node]) -> tuple[list[Node], list[float]]:
        if not nodes:
            return [], []

        max_depth = self.config.algo.max_depth
        max_child = self.config.algo.max_child
        batch_size = len(nodes)
        nodes = nodes.copy()
        env, node_prompts, replay_done = self.prepare_env(nodes)
        final_rewards = [0.0] * batch_size
        done_mask = replay_done.copy()

        def mark_api_finished():
            for i, node in enumerate(nodes):
                if not done_mask[i]:
                    node.stop_reason = "env finished"
                    node.terminal = True
                    done_mask[i] = True

        try:
            for i, replay_finished in enumerate(replay_done):
                if replay_finished:
                    nodes[i].stop_reason = "env finished during replay"
                    nodes[i].terminal = True

            if not all(done_mask):
                actions = [
                    nodes[i].action if not done_mask[i] else "look"
                    for i in range(batch_size)
                ]
                assert all(action is not None for action in actions)
                try:
                    observations, rewards, dones = env.step(actions)
                except RuntimeError as error:
                    if "has finished" not in str(error):
                        raise
                    mark_api_finished()
                else:
                    for i, node in enumerate(nodes):
                        if done_mask[i]:
                            continue
                        node.execute_result = observations[i]
                        node.state = env.get_state(i)
                        node_prompts[i].update(action=node.response, result=observations[i])
                        if dones[i]:
                            node.stop_reason = "complete"
                            node.terminal = True
                            final_rewards[i] = rewards[i]
                            done_mask[i] = True

            current_depth = nodes[0].depth
            error_count = [0] * batch_size
            last_responses = [node.response for node in nodes]

            for _ in range(max_depth - current_depth):
                if all(done_mask):
                    break

                prompts = [
                    str(node_prompts[i])
                    for i in range(batch_size)
                    if not done_mask[i]
                ]
                active_responses = get_batch_completion(
                    prompts=prompts,
                    model_config=self.config.model,
                    engine=self.engine,
                )

                responses = []
                active_index = 0
                for is_done in done_mask:
                    if is_done:
                        responses.append("")
                    else:
                        responses.append(active_responses[active_index].strip())
                        active_index += 1

                actions = [
                    "look" if done_mask[i] else self.Prompt.extract_action(responses[i])
                    for i in range(batch_size)
                ]
                try:
                    observations, rewards, dones = env.step(actions)
                except RuntimeError as error:
                    if "has finished" not in str(error):
                        raise
                    mark_api_finished()
                    break

                for i in range(batch_size):
                    if done_mask[i]:
                        continue
                    response = responses[i]
                    action = actions[i]
                    observation = observations[i]
                    reward = rewards[i]
                    done = dones[i]

                    error_count[i] = error_count[i] + 1 if observation == self.error_ob else 0
                    child_node = self.TreeNode(parent=nodes[i], max_expand=max_child)
                    child_node.action = action
                    child_node.response = response
                    child_node.execute_result = observation
                    child_node.state = env.get_state(i)
                    nodes[i] = child_node
                    node_prompts[i].update(action=response, result=observation)

                    if done:
                        child_node.stop_reason = "complete"
                        final_rewards[i] = reward
                    elif error_count[i] >= 3:
                        child_node.stop_reason = "3 errors"
                    elif response == last_responses[i]:
                        child_node.stop_reason = "duplicate response"

                    if child_node.stop_reason is not None:
                        child_node.terminal = True
                        done_mask[i] = True
                    else:
                        last_responses[i] = response

            for i, node in enumerate(nodes):
                if not done_mask[i]:
                    node.stop_reason = "reach max depth"
                    node.terminal = True

            return nodes, final_rewards
        finally:
            env.close()

    def back_propagate(self, node: Node, reward: float) -> None:
        current_node = node
        steps = 0
        while current_node is not None:
            current_node.visits += 1
            current_node.reward.append(reward)
            current_node.step_cost.append(steps)
            current_node.update_value()
            current_node = current_node.parent
            steps += 1

    def best_child(self, node: Node) -> Optional[Node]:
        if not node.children:
            return None
        return max(node.children, key=lambda n: n.node_value())

    def run(self, env_id: str) -> Node:
        num_simulations = self.config.algo.max_simulations
        max_child = self.config.algo.max_child

        Node._reset_id_counter()
        root_node = self.TreeNode(parent=None, max_expand=max_child, env_id=env_id)

        for _ in range(num_simulations):
            while True:
                node = self.select(root_node)
                if not node.is_terminal():
                    node = self.expand(node=node)
                if node is not None:
                    break

            end_nodes, rewards = self.simulate(nodes=[node])
            end_node, reward = end_nodes[0], rewards[0]
            self.back_propagate(end_node, reward)

        return root_node

class CompleteMCTS(MCTS):
    def __init__(self, config: Config, engine: LLM | None = None):
        super().__init__(config, engine)

    def run(self, env_id: str) -> Node:
        num_simulations = self.config.algo.max_simulations
        max_child = self.config.algo.max_child

        Node._reset_id_counter()
        root_node = self.TreeNode(parent=None, max_expand=max_child, env_id=env_id)

        while len(root_node.reward) < num_simulations:
            node = self.select(root_node)
            simulate_nodes = []
            while not node.fully_expanded():
                child_node = self.expand(node)
                if child_node is None:
                    break
                simulate_nodes.append(child_node)

            terminal_nodes, rewards = self.simulate(simulate_nodes)
            for terminal_node, reward in zip(terminal_nodes, rewards):
                self.back_propagate(terminal_node, reward)

        return root_node


def node_to_dict(node: Node) -> dict:
    return {
        "id": node.id,
        "ob": node.ob,
        "name": node.name,
        "parent_id": node.parent.id if node.parent else None,
        "children_ids": [child.id for child in node.children],
        "visits": node.visits,
        "q_value": node.q_value,
        "response": node.response,
        "action": node.action,
        "execute_result": node.execute_result,
        "reward": node.reward,
        "step_cost": node.step_cost,
        "terminal": node.terminal,
        "depth": node.depth,
        "max_expand": node.max_expand,
        "can_expand": node.can_expand,
        "env_id": node.env_id,
        "stop_reason": node.stop_reason,
        "generation_probability": getattr(node, "generation_probability", None),
        "self_eval_confidence": getattr(node, "self_eval_confidence", None),
        "self_eval_score": getattr(node, "self_eval_score", None),
        "best_first_value": getattr(node, "best_first_value", None),
        "best_first_value_counts": getattr(node, "best_first_value_counts", None),
        "best_first_priority": getattr(node, "best_first_priority", None),
        "best_first_action_votes": getattr(node, "best_first_action_votes", None),
        "best_first_selected": getattr(node, "best_first_selected", False),
        "best_first_best_node_id": getattr(node, "best_first_best_node_id", None),
        "best_first_best_value": getattr(node, "best_first_best_value", None),
        "best_first_evaluations": getattr(node, "best_first_evaluations", None),
        "coat_memory": getattr(node, "coat_memory", None),
        "coat_generation_prompt": getattr(node, "coat_generation_prompt", None),
        "coat_generation_score": getattr(node, "coat_generation_score", None),
        "coat_association_score": getattr(node, "coat_association_score", None),
        "coat_evaluation_valid": getattr(node, "coat_evaluation_valid", None),
        "coat_evaluation_response": getattr(node, "coat_evaluation_response", None),
        "coat_value": getattr(node, "coat_value", None),
        "coat_visits": getattr(node, "coat_visits", None),
        "coat_env_reward": getattr(node, "coat_env_reward", None),
        "coat_iterations": getattr(node, "coat_iterations", None),
        "generation_prompt": getattr(node, "generation_prompt", None),
        "bmcts_tree_active": getattr(node, "bmcts_tree_active", None),
        "bmcts_search_node": getattr(node, "bmcts_search_node", None),
        "bmcts_epoch": getattr(node, "bmcts_epoch", None),
        "bmcts_candidate_epoch": getattr(node, "bmcts_candidate_epoch", None),
        "bmcts_visits": getattr(node, "bmcts_visits", None),
        "bmcts_reward_sum": getattr(node, "bmcts_reward_sum", None),
        "bmcts_reward_square_sum": getattr(node, "bmcts_reward_square_sum", None),
        "bmcts_active_children_ids": getattr(node, "bmcts_active_children_ids", None),
        "bmcts_depth_visits": getattr(node, "bmcts_depth_visits", None),
        "bmcts_pruning_events": getattr(node, "bmcts_pruning_events", None),
        "bmcts_completed_rollouts": getattr(node, "bmcts_completed_rollouts", None),
        "bmcts_best_reward": getattr(node, "bmcts_best_reward", None),
        "bmcts_best_leaf_id": getattr(node, "bmcts_best_leaf_id", None),
        "tree_rpo_rollouts": getattr(node, "tree_rpo_rollouts", None),
        "tree_rpo_budget": getattr(node, "tree_rpo_budget", None),
        "tree_rpo_env_actions": getattr(node, "tree_rpo_env_actions", None),
        "tree_rpo_unused_budget": getattr(node, "tree_rpo_unused_budget", None),
        "mc_nest_q": getattr(node, "mc_nest_q", None),
        "mc_nest_visits": getattr(node, "mc_nest_visits", None),
        "mc_nest_rewards": getattr(node, "mc_nest_rewards", None),
        "mc_nest_draft": getattr(node, "mc_nest_draft", None),
        "mc_nest_critique": getattr(node, "mc_nest_critique", None),
        "mc_nest_uct": getattr(node, "mc_nest_uct", None),
        "mc_nest_rollouts": getattr(node, "mc_nest_rollouts", None),
        "mc_nest_selection_fallbacks": getattr(node, "mc_nest_selection_fallbacks", None),
        "mc_nest_best_node_id": getattr(node, "mc_nest_best_node_id", None),
    }


def serialize_node(root: Node) -> list[dict]:
    nodes_list = [node_to_dict(root)]
    queue = [root]

    while queue:
        current = queue.pop(0)
        for child in current.children:
            nodes_list.append(node_to_dict(child))
            queue.append(child)

    return nodes_list
