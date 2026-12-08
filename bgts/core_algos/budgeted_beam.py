"""Experimental BGTS sampling: diverse beams, recoverable pruning and milestones.

Uses only observed training transitions and binary environment returns. Decoding,
rollout termination, child/beam limits and the GRPO builder are inherited unchanged.
"""
import math

from .base import Node
from .rollout_comparison import RolloutSearch


class BudgetedBeamSearch(RolloutSearch):
    def __init__(self, config):
        super().__init__(config, 'beam_search')
        self.milestone_expansions = 0
        self.frontier_recoveries = 0

    @staticmethod
    def semantic_key(node):
        # Keep reasoning responses in the dataset, but do not spend both beam
        # slots on exactly the same sequence of executed environment actions.
        return tuple(node.action_history())

    def selection_value(self, node):
        siblings = node.parent.children if node.parent else [node]
        rewards = [reward for sibling in siblings if sibling.action == node.action
                   for reward in sibling.reward]
        # Pool repeated actions before ranking their noisy single-rollout values.
        # Beta(1,1) posterior: optimistic value without a new tuned coefficient.
        successes, count = sum(rewards), len(rewards)
        alpha, beta = successes + 1, count - successes + 1
        total = alpha + beta
        value = alpha / total + math.sqrt(alpha * beta / (total * total * (total + 1)))
        # A temporarily invalid action can still have a successful repair. Its
        # measured return must outrank a clean-looking but unsuccessful branch.
        return (value, node.execute_result != self.error_ob, node.depth)

    def diverse_beam(self, candidates, limit):
        selected, seen = [], set()
        for node in sorted(candidates, key=self.selection_value, reverse=True):
            key = self.semantic_key(node)
            if key in seen:
                continue
            selected.append(node)
            seen.add(key)
            if len(selected) == limit:
                break
        return selected

    @staticmethod
    def nodes(root):
        pending = [root]
        while pending:
            node = pending.pop()
            yield node
            pending.extend(reversed(node.children))

    def frontier(self, root):
        return [node for node in self.nodes(root)
                if not node.is_terminal() and not node.fully_expanded()]

    def is_milestone(self, node):
        # Inventory changes expose late decisions: lighting a held object and
        # searching for a second object after the first placement. No goal IDs,
        # hidden state, test outcomes or modified environment reward are used.
        observation = node.execute_result or ''
        first_error = (observation == self.error_ob and node.parent is not None
                       and node.parent.execute_result != self.error_ob)
        return observation.startswith(('You pick up ', 'You put ')) or first_error

    def run(self, env_id):
        Node._reset_id_counter()
        root = self.TreeNode(parent=None, max_expand=self.config.algo.max_child, env_id=env_id)
        budget = self.config.algo.max_simulations
        beam = [root]
        sampled_milestones = set()
        while self.rollouts < budget:
            beam = [node for node in beam if self.live(node)]
            frontier = self.frontier(root)
            if not beam:
                if not frontier:
                    raise RuntimeError(f'BGTS frontier exhausted after {self.rollouts}/{budget} rollouts')
                beam = self.diverse_beam(frontier, self.config.algo.beam_size)
                self.frontier_recoveries += 1
            milestones = [node for node in frontier if self.is_milestone(node)
                          and self.semantic_key(node) not in sampled_milestones]
            if milestones:
                chosen = max(milestones, key=self.selection_value)
                ordinary = self.diverse_beam(
                    [node for node in beam if self.semantic_key(node) != self.semantic_key(chosen)],
                    self.config.algo.beam_size)
                beam = [chosen] + ordinary[:self.config.algo.beam_size - 1]
                sampled_milestones.add(self.semantic_key(chosen))
                self.milestone_expansions += 1
            starts = []
            for parent in beam:
                slots = min(parent.max_expand - len(parent.children), budget - self.rollouts - len(starts))
                if slots > 0 and not parent.fully_expanded():
                    starts.extend(self.propose(parent, slots))
            if starts:
                # The environment replay API requires equal-depth prefixes in
                # each batch; milestone and ordinary prefixes can differ.
                for depth in sorted({node.depth for node in starts}):
                    self.simulate_rollouts([node for node in starts if node.depth == depth])
            candidates = [child for parent in beam for child in parent.children if self.live(child)]
            beam = self.diverse_beam(candidates, self.config.algo.beam_size)
        assert self.rollouts == len(root.reward) == budget
        return root
