from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM


from .configs import Config
from .mcts import Node, MCTS


class BeamSearch(MCTS):
    def __init__(self, config: Config, engine: Optional["LLM"]=None):
        super().__init__(config, engine)


    def run(self, env_id):
        Node._reset_id_counter()

        max_simulations = self.config.algo.max_simulations
        max_child = self.config.algo.max_child
        beam_size = self.config.algo.beam_size
        max_iterations = self.config.algo.max_depth

        root_node = self.TreeNode(parent=None, max_expand=max_child, env_id=env_id)
        current_beam = [root_node]

        for _ in range(max_iterations):
            if not current_beam:
                break

            num_rollout = len(root_node.reward)
            if num_rollout >= max_simulations:
                break

            expanded_nodes = []
            simulate_nodes = []

            for node in current_beam:
                if node.is_terminal():
                    continue

                while not node.fully_expanded():
                    child_node = self.expand(node)
                    if child_node is None:
                        break
                    simulate_nodes.append(child_node)

                expanded_nodes.extend(node.children)

            if simulate_nodes:
                terminal_nodes, rewards = self.simulate(simulate_nodes)

                for terminal_node, reward in zip(terminal_nodes, rewards):
                    self.back_propagate(terminal_node, reward)

            ########################## 这里有改动 ############################
            current_beam = sorted(
                expanded_nodes,
                key=lambda node: node.node_value(),
                reverse=True,
            )[:beam_size]

            ########################## 这里有改动 ############################
            # # 终止节点保留在搜索树中用于回传奖励，但不能占用下一轮 beam 名额
            # candidate_nodes = [node for node in expanded_nodes if not node.is_terminal()]
            # candidate_nodes.sort(reverse=True, key=lambda n: n.node_value())
            # current_beam = candidate_nodes[:beam_size]

        return root_node
