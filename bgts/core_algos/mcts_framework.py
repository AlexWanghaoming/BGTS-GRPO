"""A small, environment-agnostic Monte Carlo Tree Search framework.

The framework follows the search flow used by :mod:`bgts.core_algos.mcts`, but
keeps model generation and environment execution behind a minimal interface so
that it can also be used without vLLM or the ALFWorld/WebShop services.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Generic, Hashable, Optional, Protocol, Sequence, TypeVar


StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT", bound=Hashable)


class MCTSEnvironment(Protocol[StateT, ActionT]):
    """Problem-specific operations required by :class:`MCTS`."""

    def legal_actions(self, state: StateT) -> Sequence[ActionT]:
        """Return all actions that may be expanded from ``state``."""

    def step(self, state: StateT, action: ActionT) -> tuple[StateT, float, bool]:
        """Apply an action and return ``(next_state, reward, terminal)``.

        ``state`` should be treated as immutable. If it is mutable, this method
        must copy it before applying the action.
        """

    def rollout_action(self, state: StateT, actions: Sequence[ActionT]) -> ActionT:
        """Choose an action during simulation (random, heuristic, or model-based)."""


@dataclass
class MCTSConfig:
    max_simulations: int = 50
    max_depth: int = 15
    max_children: Optional[int] = 4
    exploration_weight: float = math.sqrt(2.0)
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_simulations <= 0:
            raise ValueError("max_simulations must be positive")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be positive")
        if self.max_children is not None and self.max_children <= 0:
            raise ValueError("max_children must be positive or None")
        if self.exploration_weight < 0:
            raise ValueError("exploration_weight must be non-negative")


@dataclass
class MCTSNode(Generic[StateT, ActionT]):
    state: StateT
    parent: Optional["MCTSNode[StateT, ActionT]"] = field(
        default=None, repr=False
    )
    action: Optional[ActionT] = None
    reward_from_parent: float = 0.0
    terminal: bool = False
    depth: int = 0
    children: list["MCTSNode[StateT, ActionT]"] = field(default_factory=list)
    visits: int = 0
    q_value: float = 0.0
    untried_actions: Optional[list[ActionT]] = field(default=None, repr=False)

    @property
    def mean_value(self) -> float:
        return self.q_value / self.visits if self.visits else float("-inf")

    def trail(self) -> list["MCTSNode[StateT, ActionT]"]:
        node: Optional[MCTSNode[StateT, ActionT]] = self
        path = []
        while node is not None:
            path.append(node)
            node = node.parent
        return list(reversed(path))


class MCTS(Generic[StateT, ActionT]):
    """Classic UCT-based MCTS with pluggable environment and rollout policy."""

    def __init__(self, env: MCTSEnvironment[StateT, ActionT], config: MCTSConfig):
        self.env = env
        self.config = config
        self._random = random.Random(config.seed)

    def search(self, initial_state: StateT) -> MCTSNode[StateT, ActionT]:
        """Build and return a search tree rooted at ``initial_state``."""
        root = MCTSNode[StateT, ActionT](state=initial_state)

        for _ in range(self.config.max_simulations):
            selected = self._select(root)
            expanded = self._expand(selected)
            reward = self._simulate(expanded)
            self._backpropagate(expanded, reward)

        return root

    def best_child(
        self, node: MCTSNode[StateT, ActionT]
    ) -> Optional[MCTSNode[StateT, ActionT]]:
        """Return the most visited child, using mean value as a tie-breaker."""
        if not node.children:
            return None
        return max(node.children, key=lambda child: (child.visits, child.mean_value))

    def best_action(self, root: MCTSNode[StateT, ActionT]) -> Optional[ActionT]:
        child = self.best_child(root)
        return child.action if child is not None else None

    def _actions(self, node: MCTSNode[StateT, ActionT]) -> list[ActionT]:
        if node.untried_actions is None:
            actions = list(dict.fromkeys(self.env.legal_actions(node.state)))
            if self.config.max_children is not None:
                actions = actions[: self.config.max_children]
            node.untried_actions = actions
        return node.untried_actions

    def _select(self, node: MCTSNode[StateT, ActionT]) -> MCTSNode[StateT, ActionT]:
        while not node.terminal and node.depth < self.config.max_depth:
            if self._actions(node):
                return node
            if not node.children:
                node.terminal = True
                return node
            node = self._ucb_child(node)
        return node

    def _ucb_child(
        self, node: MCTSNode[StateT, ActionT]
    ) -> MCTSNode[StateT, ActionT]:
        log_parent_visits = math.log(max(1, node.visits))

        def score(child: MCTSNode[StateT, ActionT]) -> float:
            if child.visits == 0:
                return float("inf")
            exploitation = child.q_value / child.visits
            exploration = self.config.exploration_weight * math.sqrt(
                log_parent_visits / child.visits
            )
            return exploitation + exploration

        scores = [(score(child), child) for child in node.children]
        maximum = max(value for value, _ in scores)
        candidates = [child for value, child in scores if value == maximum]
        return self._random.choice(candidates)

    def _expand(
        self, node: MCTSNode[StateT, ActionT]
    ) -> MCTSNode[StateT, ActionT]:
        if node.terminal or node.depth >= self.config.max_depth:
            return node

        actions = self._actions(node)
        if not actions:
            return node

        action = actions.pop(self._random.randrange(len(actions)))
        next_state, reward, terminal = self.env.step(node.state, action)
        child = MCTSNode(
            state=next_state,
            parent=node,
            action=action,
            reward_from_parent=reward,
            terminal=terminal,
            depth=node.depth + 1,
        )
        node.children.append(child)
        return child

    def _simulate(self, node: MCTSNode[StateT, ActionT]) -> float:
        total_reward = node.reward_from_parent
        state = node.state
        terminal = node.terminal
        depth = node.depth

        while not terminal and depth < self.config.max_depth:
            actions = list(self.env.legal_actions(state))
            if not actions:
                break
            action = self.env.rollout_action(state, actions)
            state, reward, terminal = self.env.step(state, action)
            total_reward += reward
            depth += 1

        return total_reward

    @staticmethod
    def _backpropagate(node: MCTSNode[StateT, ActionT], reward: float) -> None:
        while node is not None:
            node.visits += 1
            node.q_value += reward
            node = node.parent


class RandomRolloutMixin(Generic[StateT, ActionT]):
    """Convenience mixin for environments that use random rollout actions."""

    def rollout_action(self, state: StateT, actions: Sequence[ActionT]) -> ActionT:
        del state
        return random.choice(actions)
