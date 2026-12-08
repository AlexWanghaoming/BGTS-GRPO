from collections import defaultdict
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM

from .configs import Config
from .mcts import MCTS


class TwoLevelBeamSearch(MCTS):
    """Two-Level Beam Search (BGTS variant).

    Unlike standard BeamSearch which selects the next beam only from the
    newly expanded children (same depth), this variant pools the *parent*
    nodes that still have expansion budget together with the *new children*,
    then picks the top ``beam_size`` nodes across both levels for the next
    expansion round.

    This allows promising parent nodes to survive in the beam and continue
    exploring alternative child actions even when their first few children
    look unpromising, mitigating the false-negative pruning problem of
    greedy layer-wise beam search while keeping beam-size-bounded compute.
    """

    def __init__(self, config: Config, engine: Optional["LLM"] = None):
        super().__init__(config, engine)

    def run(self, env_id: str):
        from .base import Node

        Node._reset_id_counter()

        max_simulations = self.config.algo.max_simulations
        max_child = self.config.algo.max_child
        beam_size = self.config.algo.beam_size
        max_iterations = self.config.algo.max_depth
        expand_branch = getattr(self.config.algo, "expand_branch", 1)
        if expand_branch < 1:
            expand_branch = 1
        if expand_branch > max_child:
            expand_branch = max_child

        root_node = self.TreeNode(parent=None, max_expand=max_child, env_id=env_id)
        open_set: list[Node] = [root_node]

        for _ in range(max_iterations):
            if not open_set:
                break

            num_rollout = len(root_node.reward)
            if num_rollout >= max_simulations:
                break

            new_children: list[Node] = []

            for node in open_set:
                if node.is_terminal() or node.fully_expanded():
                    continue
                for _ in range(expand_branch):
                    if node.fully_expanded():
                        break
                    child_node = self.expand(node)
                    if child_node is None:
                        break
                    new_children.append(child_node)

            # Simulate children grouped by depth (prepare_env requires same depth + same env_id)
            if new_children:
                by_depth: dict[int, list[Node]] = defaultdict(list)
                for child in new_children:
                    by_depth[child.depth].append(child)
                for _depth, depth_children in sorted(by_depth.items()):
                    terminal_nodes, rewards = self.simulate(depth_children)
                    for terminal_node, reward in zip(terminal_nodes, rewards):
                        self.back_propagate(terminal_node, reward)

            candidate_pool: list[Node] = []
            seen_ids: set[int] = set()

            def _add(node: Node):
                if node.is_terminal():
                    return
                if node.fully_expanded():
                    return
                nid = id(node)
                if nid in seen_ids:
                    return
                seen_ids.add(nid)
                candidate_pool.append(node)

            for node in open_set:
                _add(node)
            for child in new_children:
                _add(child)

            open_set = sorted(
                candidate_pool,
                key=lambda node: node.node_value(),
                reverse=True,
            )[:beam_size]

        return root_node
