"""Baier 与 Winands (2012) BMCTS：独立维护搜索树与完整轨迹档案。"""
from collections import Counter
import math
import random

from .base import Node
from .llm_api import get_completion
from .mcts import MCTS


def ucb1_tuned(mean, variance, visits, parent_visits, exploration):
    if visits == 0:
        return float('inf')
    log_term = 2 * math.log(max(1, parent_visits)) / visits
    bound = max(0., variance) + math.sqrt(log_term)
    return mean + exploration * math.sqrt(log_term * min(.25, bound))


class BMCTS(MCTS):
    def __init__(self, config, engine=None):
        super().__init__(config, engine)
        if config.algo.max_child < 2 or config.algo.max_depth < 1 or config.algo.max_simulations < 1:
            raise ValueError('BMCTS requires width>=2, depth>=1, simulations>=1')
        if config.algo.beam_size < 1 or config.algo.bmcts_simulation_limit < 1:
            raise ValueError('BMCTS requires positive W and L')
        if not math.isfinite(config.algo.bmcts_exploration) or config.algo.bmcts_exploration < 0:
            raise ValueError('BMCTS exploration must be finite and nonnegative')
        self.rng = random.Random(config.algo.bmcts_seed)
        self.active = {}
        self.edges = {}
        self.depth_visits = Counter()
        self.pruned_depths = set()
        self.events = []

    def _insert(self, node):
        self.active[node.id] = node
        self.edges[node.id] = []
        node.bmcts_tree_active = True
        node.bmcts_search_node = True
        node.bmcts_epoch = 0
        node.bmcts_expandable = True
        node.bmcts_visits = 0
        node.bmcts_reward_sum = 0.
        node.bmcts_reward_square_sum = 0.

    def _expand(self, parent):
        prompt = str(self.Prompt(env_path=parent.env_id, task=parent.ob,
                                 history=parent.history(), few_shot=self.config.algo.use_fewshot))
        seen = {n.response for n in self.edges[parent.id]}
        # LLM 动作空间以有限次数的新候选提议近似，不能视为穷举合法动作。
        for _ in range(3 * self.config.algo.max_child):
            response = get_completion(prompt=prompt, model_config=self.config.model,
                                      engine=self.engine).strip()
            action = self.Prompt.extract_action(response).strip()
            if response and action and response not in seen:
                child = self.TreeNode(parent=parent, max_expand=self.config.algo.max_child)
                child.response, child.action = response, action
                child.generation_prompt = prompt
                child.bmcts_candidate_epoch = parent.bmcts_epoch
                self._insert(child)
                self.edges[parent.id].append(child)
                return child
        parent.bmcts_expandable = False
        return None

    def _select(self, root):
        current, traversed = root, []
        locked_depth = max(self.pruned_depths, default=0)
        while True:
            traversed.append(current)
            if current.terminal:
                return current, traversed
            children = self.edges[current.id]
            if (current.depth >= locked_depth and current.bmcts_expandable
                    and len(children) < self.config.algo.max_child):
                child = self._expand(current)
                if child is not None:
                    # 新插入的节点本轮参与回传，但尚未作为树内节点被选择穿过。
                    return child, traversed
            if not children:
                raise RuntimeError('BMCTS active frontier has no selectable action')
            scores = [ucb1_tuned(
                n.bmcts_reward_sum / n.bmcts_visits if n.bmcts_visits else 0.,
                n.bmcts_reward_square_sum / n.bmcts_visits -
                (n.bmcts_reward_sum / n.bmcts_visits) ** 2 if n.bmcts_visits else 0.,
                n.bmcts_visits, current.bmcts_visits, self.config.algo.bmcts_exploration)
                for n in children]
            best = max(scores)
            current = self.rng.choice([n for n, score in zip(children, scores) if score == best])

    def _prune(self, depth, simulation):
        candidates = [n for n in self.active.values() if n.depth == depth]
        if not candidates:
            return
        # 访问次数排序；同访问次数用固定seed打破平局，不用收益作为次排序键。
        self.rng.shuffle(candidates)
        kept = sorted(candidates, key=lambda n: n.bmcts_visits, reverse=True)[:self.config.algo.beam_size]
        closure = {ancestor.id for n in kept for ancestor in n.trail()}
        removed = set(self.active) - closure
        for index in removed:
            self.active[index].bmcts_tree_active = False
        self.active = {i: n for i, n in self.active.items() if i in closure}
        self.edges = {i: [n for n in children if n.id in closure]
                      for i, children in self.edges.items() if i in closure}
        for node in kept:
            node.bmcts_epoch += 1
            node.bmcts_expandable = True
        self.pruned_depths.add(depth)
        self.events.append(dict(simulation=simulation, depth=depth,
            depth_visits=self.depth_visits[depth], candidates=len(candidates),
            kept_ids=[n.id for n in kept], kept_visits=[n.bmcts_visits for n in kept],
            removed_ids=sorted(removed)))

    def simulate(self, nodes):
        if len(nodes) != 1 or not nodes[0].terminal:
            return super().simulate(nodes)
        # 重访终止树节点时真实重放到该动作，不在启发式截断叶之后续写。
        node = nodes[0]
        env, _, replay_done = self.prepare_env(nodes)
        try:
            if replay_done[0]:
                raise RuntimeError('BMCTS terminal prefix finished before its final action')
            observations, rewards, dones = env.step([node.action])
            if observations[0] != node.execute_result:
                raise RuntimeError('BMCTS terminal replay observation changed')
            return nodes, [float(rewards[0]) if dones[0] else 0.]
        finally:
            env.close()

    def run(self, env_id):
        # run 可重复调用，不继承上一任务的搜索状态。
        self.active, self.edges = {}, {}
        self.depth_visits, self.pruned_depths, self.events = Counter(), set(), []
        Node._reset_id_counter()
        root = self.TreeNode(parent=None, max_expand=self.config.algo.max_child, env_id=env_id)
        self._insert(root)
        best_reward, best_leaf = -float('inf'), None
        for simulation in range(1, self.config.algo.max_simulations + 1):
            start, traversed = self._select(root)
            leaves, rewards = self.simulate([start])
            leaf, reward = leaves[0], float(rewards[0])
            if leaf.stop_reason in ('env finished', 'env finished during replay'):
                raise RuntimeError('BMCTS prefix unexpectedly finished during replay')
            if not math.isfinite(reward) or not 0 <= reward <= 1:
                raise ValueError('BMCTS expects normalized finite rewards in [0,1]')
            self.back_propagate(leaf, reward)
            for node in leaf.trail():
                if node.id in self.active:
                    node.bmcts_visits += 1
                    node.bmcts_reward_sum += reward
                    node.bmcts_reward_square_sum += reward * reward
            for node in traversed:
                if node.depth:
                    self.depth_visits[node.depth] += 1
            if reward > best_reward:
                best_reward, best_leaf = reward, leaf.id
            for depth in sorted(self.depth_visits):
                if depth not in self.pruned_depths and self.depth_visits[depth] >= self.config.algo.bmcts_simulation_limit:
                    self._prune(depth, simulation)
        queue = [root]
        while queue:
            node = queue.pop()
            queue.extend(node.children)
            node.bmcts_active_children_ids = [n.id for n in self.edges.get(node.id, [])]
        root.bmcts_depth_visits = dict(self.depth_visits)
        root.bmcts_pruning_events = self.events
        root.bmcts_completed_rollouts = len(root.reward)
        root.bmcts_best_reward, root.bmcts_best_leaf_id = best_reward, best_leaf
        return root
