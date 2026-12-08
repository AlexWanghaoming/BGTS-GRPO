"""CoAT (Pan et al., Findings EMNLP 2025), adapted to interactive agents.

Section 3, Eqs. (2)--(5) and Algorithm 1 define association-conditioned
generation, joint evaluation, UCT and weighted backups. Environment outcomes
replace the paper's answer-completion reward model. Search scores never enter
the environment-return fields used by the dataset builder.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import replace

from .base import Node
from .llm_api import get_batch_completion
from .mcts import MCTS


_EVALUATION_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "coat_evaluation",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "generation": {"type": "number", "minimum": 0, "maximum": 1},
                "association": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["generation", "association"],
            "additionalProperties": False,
        },
    },
}


def parse_evaluation(response: str) -> tuple[float, float, bool]:
    """Read both normalized scores; malformed evaluations fail closed."""
    text = response.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        result = json.loads(text)
        scores = [result[key] for key in ("generation", "association")]
        if any(type(score) not in (int, float) or not math.isfinite(score)
               or not 0 <= score <= 1 for score in scores):
            raise ValueError("scores must be finite numbers in [0, 1]")
        return float(scores[0]), float(scores[1]), True
    except (ValueError, TypeError, KeyError):
        return 0.0, 0.0, False


class CoAT(MCTS):
    def __init__(self, config, engine=None):
        super().__init__(config, engine)
        algo = config.algo
        for key in ("max_simulations", "max_child", "coat_memory_max_tokens"):
            if getattr(algo, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if algo.max_depth != -1 and algo.max_depth <= 0:
            raise ValueError("max_depth must be positive or -1")
        for key in ("coat_beta", "coat_exploration_weight"):
            value = getattr(algo, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and non-negative")
        # Agent stop sequences must not truncate memory or structured evaluations.
        auxiliary = config.coat_model if config.coat_model.model_name else config.model
        self.aux_engine = None if config.coat_model.model_name else engine
        self.memory_model = replace(auxiliary, stop=None, max_tokens=algo.coat_memory_max_tokens)
        self.eval_model = replace(auxiliary, stop=None, temperature=0.0, max_tokens=128)

    def _memories(self, node: Node) -> str:
        return "\n".join(
            f"Step {item.depth}: {item.coat_memory}"
            for item in node.trail() if getattr(item, "coat_memory", "")
        )

    def _generation_prompt(self, node: Node) -> str:
        prompt = str(self.Prompt(env_path=node.env_id, task=node.ob,
                                 history=node.history(), few_shot=self.config.algo.use_fewshot))
        memories = self._memories(node)
        if memories:
            prompt += "\nAssociative memory (suggestions, subordinate to observations):\n" + memories + "\n"
        if self.config.method.env_name == "alfworld":
            prompt += "\nReturn only the next environment action, prefixed with '> '.\n"
        else:
            prompt += "\nReturn only the next environment action as 'Action: search[...]', " \
                      "'Action: click[...]', or 'Action: think[...]'.\n"
        return prompt

    def _context(self, node: Node) -> str:
        parts = [f"Task and initial observation:\n{node.ob}"]
        for item in node.trail()[1:]:
            parts.append(f"Step {item.depth} action: {item.response}\nObservation: {item.execute_result}")
        return "\n".join(parts)

    def _associate_and_evaluate(self, nodes: list[Node]) -> None:
        if not nodes:
            return
        contexts = [self._context(node) for node in nodes]
        prompts = []
        for node, context in zip(nodes, contexts):
            previous = self._memories(node.parent) if node.parent else ""
            prompts.append(
                "CoAT association\nSupply concise, useful associative knowledge for the next action. "
                "Add only relevant information not already in the trajectory or ancestral memories. "
                "Do not invent object locations, item IDs, task completion or observations. "
                "Distinguish general knowledge from observed facts. Return empty text if nothing useful "
                "can be added. Do not issue an action.\n" + context
                + "\nAncestral memories:\n" + previous
            )
        memories = get_batch_completion(prompts=prompts, model_config=self.memory_model, engine=self.aux_engine)
        evaluation_prompts = []
        for node, context, memory in zip(nodes, contexts, memories):
            node.coat_memory = memory.strip()
            evaluation_prompts.append(
                "CoAT evaluation\nEvaluate the last generated action and its associative memory "
                "separately using the task and observed trajectory. generation: correctness, feasibility "
                "and progress of the last action toward the task. association: relevance, novelty, "
                "conciseness and consistency of the new memory with the generated action and observations. "
                "Penalize redundancy and unsupported claims; an empty memory scores zero. "
                "Both scores must be numbers in [0,1]. Return only JSON with keys generation and association.\n"
                + context + "\nAncestral memories:\n"
                + (self._memories(node.parent) if node.parent else "")
                + "\nNew associative memory:\n" + node.coat_memory
            )
        evaluations = get_batch_completion(prompts=evaluation_prompts, model_config=self.eval_model,
                                           engine=self.aux_engine,
                                           response_format=_EVALUATION_FORMAT if self.aux_engine is None else None)
        for node, response in zip(nodes, evaluations):
            generation, association, valid = parse_evaluation(response)
            if not node.coat_memory:
                association = 0.0
            node.coat_generation_score = generation
            node.coat_association_score = association
            node.coat_evaluation_valid = valid
            node.coat_evaluation_response = response
            node.coat_value = generation + self.config.algo.coat_beta * association
            node.coat_visits = 1
        if not any(node.coat_evaluation_valid for node in nodes):
            raise RuntimeError(
                "No valid CoAT evaluation; configure an instruction-following coat_model. "
                f"Evaluator sample: {evaluations[0][:512]!r}"
            )

    def ucb_selection(self, node: Node, exploration_weight=None) -> Node:
        weight = self.config.algo.coat_exploration_weight if exploration_weight is None else exploration_weight
        candidates = [child for child in node.children if not getattr(child, "_coat_exhausted", False)]

        def score(child):
            count = getattr(child, "coat_visits", 0)
            if count == 0:
                return float("inf")
            return child.coat_value + weight * math.sqrt(math.log(max(1, node.coat_visits)) / count)

        scores = [score(child) for child in candidates]
        best = max(scores)
        return random.choice([child for child, value in zip(candidates, scores) if value == best])

    def select(self, node: Node):
        if getattr(node, "_coat_exhausted", False):
            return None
        while node.fully_expanded():
            available = [child for child in node.children if not getattr(child, "_coat_exhausted", False)]
            if not available:
                self._mark_exhausted(node)
                return None
            node = self.ucb_selection(node)
        return node

    @staticmethod
    def _backpropagate_values(node: Node, values: list[float]) -> None:
        """Eq. (5), with K equal to the number of actual distinct candidates."""
        count, total = len(values), sum(values)
        if not count:
            return
        while node is not None:
            visits = getattr(node, "coat_visits", 0)
            old_value = getattr(node, "coat_value", 0.0)
            node.coat_value = (old_value * visits + total) / (visits + count)
            node.coat_visits = visits + count
            node = node.parent

    @staticmethod
    def _mark_exhausted(node: Node) -> None:
        node._coat_exhausted = True
        parent = node.parent
        while parent is not None and parent.fully_expanded() and all(
            getattr(child, "_coat_exhausted", False) for child in parent.children
        ):
            parent._coat_exhausted = True
            parent = parent.parent

    def _propose(self, node: Node) -> list[Node]:
        prompt = self._generation_prompt(node)
        responses = get_batch_completion(prompts=[prompt] * self.config.algo.max_child,
                                         model_config=self.config.model, engine=self.engine)
        children, seen = [], set()
        for raw in responses:
            response = raw.strip()
            if not response:
                continue
            action = self.Prompt.extract_action(response).strip()
            if not action or action in seen:
                continue
            seen.add(action)
            child = self.TreeNode(parent=node, max_expand=self.config.algo.max_child)
            child.action, child.response = action, response
            child.coat_generation_prompt = prompt
            children.append(child)
        node.close_expand()
        if not children:
            node.stop_reason = "CoAT no distinct actions"
            self._mark_exhausted(node)
        return children

    def _execute(self, nodes: list[Node]) -> None:
        if not nodes:
            return
        env, _, replay_done = self.prepare_env(nodes)
        try:
            if any(replay_done):
                raise RuntimeError("CoAT selected a trajectory already finished during replay")
            observations, rewards, dones = env.step([node.action for node in nodes])
            for index, (node, observation, reward, done) in enumerate(zip(nodes, observations, rewards, dones)):
                node.execute_result = observation
                node.state = env.get_state(index)
                node.coat_env_reward = float(reward)
                node._consecutive_errors = (
                    getattr(node.parent, "_consecutive_errors", 0) + 1 if observation == self.error_ob else 0
                )
                if done:
                    node.mark_terminal("complete")
                elif node._consecutive_errors >= 3:
                    node.mark_terminal("3 errors")
                elif self.config.algo.max_depth != -1 and node.depth >= self.config.algo.max_depth:
                    node.mark_terminal("reach max depth")
                if node.is_terminal():
                    self.back_propagate(node, float(reward))
                    self._mark_exhausted(node)
        finally:
            env.close()

    def run(self, env_id: str) -> Node:
        Node._reset_id_counter()
        algo = self.config.algo
        root = self.TreeNode(parent=None, max_expand=algo.max_child, env_id=env_id)
        root.coat_value, root.coat_visits, root.coat_iterations = 0.0, 0, 0
        for _ in range(algo.max_simulations):
            selected = self.select(root)
            if selected is None:
                break
            children = self._propose(selected)
            root.coat_iterations += 1
            if not children:
                continue
            self._execute(children)
            self._associate_and_evaluate(children)
            self._backpropagate_values(selected, [child.coat_value for child in children])
            if algo.coat_stop_on_success and any(
                child.is_terminal() and child.coat_env_reward >= 1.0 for child in children
            ):
                break

        # Label every unfinished leaf as a finite-search cutoff, using only the
        # observed environment reward. This also closes an empty-proposal leaf.
        queue = [root]
        while queue:
            node = queue.pop()
            queue.extend(node.children)
            if not node.children and not node.is_terminal():
                node.mark_terminal(node.stop_reason or "CoAT search budget")
                self.back_propagate(node, getattr(node, "coat_env_reward", 0.0))
        return root
