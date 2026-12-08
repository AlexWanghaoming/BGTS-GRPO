"""TreeRPO 的 ALFWorld 预算适配：按层补齐同胞，叶端完整 rollout。"""
from collections import deque

from .base import Node
from .llm_api import get_completion
from .mcts import MCTS


class TreeRPO(MCTS):
    def expand(self, node):
        prompt = str(self.Prompt(env_path=node.env_id, task=node.ob,
                                 history=node.history(), few_shot=self.config.algo.use_fewshot))
        response = get_completion(prompt=prompt, model_config=self.config.model,
                                  engine=self.engine).strip()
        # 保留独立采样的重复候选，避免拒绝采样改变同胞分布。
        child = self.TreeNode(parent=node, max_expand=self.config.algo.max_child)
        child.response = response
        child.action = self.Prompt.extract_action(response)
        child.generation_prompt = prompt
        return child

    def run(self, env_id):
        width = self.config.algo.max_child
        budget = self.config.algo.max_simulations
        if width < 2 or budget < width or self.config.algo.max_depth < 1:
            raise ValueError("TreeRPO requires max_child>=2, budget>=max_child, max_depth>=1")
        Node._reset_id_counter()
        root = self.TreeNode(parent=None, max_expand=width, env_id=env_id)
        completed = 0
        pending = deque([root])
        while pending:
            parent = pending.popleft()
            if parent.is_terminal() or parent.depth >= self.config.algo.max_depth:
                continue
            needed = width - len(parent.children)
            # 不创建预算无法完成的同胞组；剩余预算明确保留，不重放已终止轨迹充数。
            if completed + needed > budget:
                break
            children = [self.expand(parent) for _ in range(needed)]
            if children:
                leaves, rewards = self.simulate(children)
                for leaf, reward in zip(leaves, rewards):
                    if leaf.stop_reason in ("env finished", "env finished during replay"):
                        raise RuntimeError("TreeRPO encountered an unexpectedly finished environment")
                    self.back_propagate(leaf, reward)
                    completed += 1
            pending.extend(parent.children)

        queue = [root]
        actions = 0
        while queue:
            parent = queue.pop()
            queue.extend(parent.children)
            for child in parent.children:
                # 同时记录 rollout 链节点的真实输入，供离线训练重建。
                child.generation_prompt = str(self.Prompt(
                    env_path=parent.env_id, task=parent.ob, history=parent.history(),
                    few_shot=self.config.algo.use_fewshot))
                actions += 1
        root.tree_rpo_rollouts = completed
        root.tree_rpo_budget = budget
        root.tree_rpo_env_actions = actions
        root.tree_rpo_unused_budget = budget - completed
        return root
