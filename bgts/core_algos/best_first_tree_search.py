"""Best-first tree search for language-model agents.

This baseline implements Algorithm 1 from Koh et al., "Tree Search for
Language Model Agents". Candidate actions are proposed by the agent model,
states are evaluated by a model-based value function, and a max-priority
frontier always expands the most promising trajectory next.
"""

from __future__ import annotations

import heapq
import re
from collections import Counter
from typing import TYPE_CHECKING, Callable, Optional


if TYPE_CHECKING:
    from vllm import LLM

from .base import Node
from .configs import Config
from .llm_api import get_batch_completion
from .mcts import MCTS


_VERDICT_PATTERN = re.compile(
    r"(?:VERDICT\s*:\s*)?(SUCCESS|ON[\s_-]*TRACK|FAILURE)"
    r"[\s.!`'\"]*$",
    re.IGNORECASE,
)
_CHOICE_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:VERDICT\s*:\s*)?([ABC])[\s.!`'\"]*$",
    re.IGNORECASE,
)
_VERDICT_VALUES = {
    "SUCCESS": 1.0,
    "ON_TRACK": 0.5,
    "FAILURE": 0.0,
    "A": 1.0,
    "B": 0.5,
    "C": 0.0,
}


def parse_value_verdict(response: str) -> float:
    """Map the evaluator's categorical verdict to the paper's state value."""
    normalized = response.strip()
    match = _VERDICT_PATTERN.search(normalized)
    if match is None:
        match = _CHOICE_PATTERN.search(normalized)
    if match is None:
        return 0.0
    verdict = re.sub(r"[\s-]+", "_", match.group(1).upper())
    return _VERDICT_VALUES.get(verdict, 0.0)


def build_value_prompt(node: Node) -> str:
    """Build a text value-function prompt from the full observed trajectory."""
    trajectory = [
        "Initial task and observation:",
        str(node.ob),
    ]
    for step, item in enumerate(node.trail()[1:], start=1):
        trajectory.extend(
            [
                f"\nStep {step} agent response:",
                str(item.response),
                f"Step {step} environment observation:",
                str(item.execute_result),
            ]
        )

    return "\n".join(
        [
            "Evaluate the current state of an autonomous agent trajectory.",
            "Use the task and every environment observation below.",
            "",
            *trajectory,
            "",
            "Classify the current state as exactly one of:",
            "- SUCCESS: the task is fully completed.",
            "- ON_TRACK: the task is not complete, but the trajectory can still lead to success.",
            "- FAILURE: the task failed or the trajectory cannot reasonably lead to success.",
            "",
            "Reason briefly, then end with exactly one line:",
            "VERDICT: SUCCESS",
            "or VERDICT: ON_TRACK",
            "or VERDICT: FAILURE",
        ]
    )


def aggregate_action_candidates(
    responses: list[str],
    extract_action: Callable[[str], str],
    branch_factor: int,
) -> list[tuple[str, str, int]]:
    """Return the top-b distinct actions by sample frequency."""
    if branch_factor <= 0:
        raise ValueError("branch_factor must be positive")

    counts: Counter[str] = Counter()
    representative: dict[str, str] = {}
    for raw_response in responses:
        response = raw_response.strip()
        if not response:
            continue
        action = extract_action(response)
        if not action:
            continue
        counts[action] += 1
        representative.setdefault(action, response)

    return [(action, representative[action], count) for action, count in counts.most_common(branch_factor)]


class BestFirstTreeSearch(MCTS):
    """Model-value-guided best-first search over environment states."""

    def __init__(self, config: Config, engine: Optional["LLM"] = None):
        super().__init__(config, engine)
        algo = self.config.algo
        if algo.max_simulations <= 0:
            raise ValueError("max_simulations must be positive")
        if algo.max_child <= 0:
            raise ValueError("max_child must be positive")
        if algo.max_depth <= 0:
            raise ValueError("max_depth must be positive")
        if algo.best_first_action_samples <= 0:
            raise ValueError("best_first_action_samples must be positive")
        if algo.best_first_value_samples <= 0:
            raise ValueError("best_first_value_samples must be positive")
        if not 0.0 <= algo.best_first_termination_threshold <= 1.0:
            raise ValueError("best_first_termination_threshold must be in [0, 1]")

    def _generation_prompt(self, node: Node) -> str:
        return str(
            self.Prompt(
                env_path=node.env_id,
                task=node.ob,
                history=node.history(),
                few_shot=self.config.algo.use_fewshot,
            )
        )

    def _evaluate(self, node: Node) -> float:
        sample_count = self.config.algo.best_first_value_samples
        prompt = build_value_prompt(node)
        responses = get_batch_completion(
            prompts=[prompt] * sample_count,
            model_config=self.config.model,
            engine=self.engine,
        )
        values = [parse_value_verdict(response) for response in responses]
        value = sum(values) / len(values)
        node.best_first_value = value
        node.best_first_value_counts = {
            "success": values.count(1.0),
            "on_track": values.count(0.5),
            "failure_or_invalid": values.count(0.0),
        }
        return value

    def _propose(self, node: Node) -> list[Node]:
        algo = self.config.algo
        prompt = self._generation_prompt(node)
        responses = get_batch_completion(
            prompts=[prompt] * algo.best_first_action_samples,
            model_config=self.config.model,
            engine=self.engine,
        )
        candidates = aggregate_action_candidates(
            responses,
            extract_action=self.Prompt.extract_action,
            branch_factor=algo.max_child,
        )

        children = []
        for action, response, count in candidates:
            child = self.TreeNode(parent=node, max_expand=algo.max_child)
            child.action = action
            child.response = response
            child.best_first_action_votes = count
            children.append(child)
        node.close_expand()
        return children

    def _execute(self, nodes: list[Node]) -> None:
        if not nodes:
            return

        max_depth = self.config.algo.max_depth
        error_ob = self.error_ob
        NOOP_ACTION = "look"
        env, _, replay_done = self.prepare_env(nodes)
        try:
            batch_size = len(nodes)
            actions = [nodes[i].action if not replay_done[i] else NOOP_ACTION for i in range(batch_size)]
            try:
                observations, rewards, dones = env.step(actions)
            except RuntimeError as e:
                if "has finished" in str(e):
                    for i, node in enumerate(nodes):
                        if not replay_done[i] and node.stop_reason is None:
                            node.mark_terminal("env finished")
                    return
                raise
            for index, (node, observation, reward, done, rdone) in enumerate(zip(nodes, observations, rewards, dones, replay_done)):
                if rdone:
                    if node.stop_reason is None:
                        node.mark_terminal("env finished")
                    continue
                node.execute_result = observation
                node.state = env.get_state(index)

                parent_errors = getattr(node.parent, "_consecutive_errors", 0)
                is_terminal, new_errors = node.check_and_mark_termination(
                    done=done,
                    error_ob=error_ob,
                    max_depth=max_depth,
                    consecutive_errors=parent_errors,
                )
                node._consecutive_errors = new_errors
                self.back_propagate(node, reward)
        finally:
            env.close()

    def run(self, env_id: str) -> Node:
        """Run Algorithm 1 and return the constructed search tree."""
        Node._reset_id_counter()
        algo = self.config.algo
        root = self.TreeNode(parent=None, max_expand=algo.max_child, env_id=env_id)

        frontier: list[tuple[float, int, Node]] = []
        push_index = 0

        def push(node: Node, priority: float) -> None:
            nonlocal push_index
            node.best_first_priority = priority
            heapq.heappush(frontier, (-priority, push_index, node))
            push_index += 1

        # The root is the only initial frontier item, so a finite sentinel keeps
        # serialized output valid JSON while still guaranteeing the first pop.
        push(root, 1.0)
        best_node = root
        # Section 3.3 uses zero plus strict improvement. This keeps the start
        # state when every evaluator sample is FAILURE/invalid; Appendix A.4's
        # pseudocode instead shows -inf/>=, which would select an arbitrary tie.
        best_value = 0.0
        evaluations = 0

        while frontier and evaluations < algo.max_simulations:
            _, _, node = heapq.heappop(frontier)
            value = self._evaluate(node)
            evaluations += 1

            if value > best_value:
                best_value = value
                best_node = node

            if value >= algo.best_first_termination_threshold:
                node.stop_reason = node.stop_reason or "value threshold reached"
                break
            if evaluations >= algo.max_simulations:
                break
            if node.is_terminal() or node.depth >= algo.max_depth:
                continue

            children = self._propose(node)
            self._execute(children)
            for child in children:
                push(child, value)

        root.best_first_best_node_id = best_node.id
        root.best_first_best_value = best_value
        root.best_first_evaluations = evaluations
        for node in best_node.trail():
            node.best_first_selected = True
        return root
