"""Self-evaluation guided stochastic beam search.

This baseline follows Xie et al. (NeurIPS 2023): each retained trajectory
samples ``max_child`` next-step candidates, combines mean token probability
with the model's P(A=correct) self-evaluation, and samples ``beam_size``
trajectories without replacement using an annealed beam temperature.
"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Optional


if TYPE_CHECKING:
    from vllm import LLM

from .base import Node
from .configs import Config
from .llm_api import (
    get_batch_choice_a_probabilities,
    get_batch_completion_with_probabilities,
)
from .mcts import MCTS


_MIN_PROBABILITY = 1e-12


def combine_log_score(
    previous_log_score: float,
    generation_probability: float,
    self_eval_confidence: float,
    lm_weight: float,
) -> float:
    """Accumulate log(P_LM**lambda * C**(1-lambda))."""
    generation_probability = max(_MIN_PROBABILITY, min(generation_probability, 1.0))
    self_eval_confidence = max(_MIN_PROBABILITY, min(self_eval_confidence, 1.0))
    return (
        previous_log_score
        + lm_weight * math.log(generation_probability)
        + (1.0 - lm_weight) * math.log(self_eval_confidence)
    )


def _selection_log_score(node: Node) -> float:
    accumulated = getattr(node, "_self_eval_log_score", 0.0)
    return accumulated / max(1, node.depth)


def select_stochastic_beam(
    candidates: list[Node],
    beam_size: int,
    temperature: float,
    rng: random.Random,
) -> list[Node]:
    """Select a beam without replacement; temperature zero is ordinary top-k."""
    if beam_size <= 0:
        raise ValueError("beam_size must be positive")
    if not candidates:
        return []

    count = min(beam_size, len(candidates))
    if temperature <= 1e-8:
        return sorted(candidates, key=_selection_log_score, reverse=True)[:count]

    remaining = list(candidates)
    selected = []
    for _ in range(count):
        logits = [_selection_log_score(node) / temperature for node in remaining]
        maximum = max(logits)
        weights = [math.exp(logit - maximum) for logit in logits]
        index = rng.choices(range(len(remaining)), weights=weights, k=1)[0]
        selected.append(remaining.pop(index))
    return selected


def build_self_eval_prompt(generation_prompt: str, candidate: str) -> str:
    """Form the paper's calibrated A/B correctness question for one action."""
    return (
        f"{generation_prompt}{candidate}\n\n"
        "# Is the proposed action above a correct and useful next step for the task?\n"
        "# (A) Correct\n"
        "# (B) Incorrect\n"
        "# Answer with only A or B.\n"
        "# Answer:"
    )


class SelfEvalBeamSearch(MCTS):
    """Stepwise Self-Evaluation Guided Stochastic Beam Search baseline."""

    def __init__(self, config: Config, engine: Optional["LLM"] = None):
        super().__init__(config, engine)
        algo = self.config.algo
        if not 0.0 <= algo.self_eval_lambda <= 1.0:
            raise ValueError("self_eval_lambda must be in [0, 1]")
        if algo.self_eval_temperature < 0.0:
            raise ValueError("self_eval_temperature must be non-negative")
        if not 0.0 <= algo.self_eval_temperature_decay <= 1.0:
            raise ValueError("self_eval_temperature_decay must be in [0, 1]")
        if algo.self_eval_top_logprobs <= 0:
            raise ValueError("self_eval_top_logprobs must be positive")
        self._rng = random.Random(algo.self_eval_seed)

    def _generation_prompt(self, node: Node) -> str:
        prompt = self.Prompt(
            env_path=node.env_id,
            task=node.ob,
            history=node.history(),
            few_shot=self.config.algo.use_fewshot,
        )
        return str(prompt)

    def _generate_candidates(
        self,
        current_beam: list[Node],
        remaining_budget: int,
    ) -> list[Node]:
        max_child = self.config.algo.max_child
        parents = []
        prompts = []
        for parent in current_beam:
            if parent.is_terminal():
                continue
            sample_count = min(max_child, remaining_budget - len(prompts))
            parents.extend([parent] * sample_count)
            prompts.extend([self._generation_prompt(parent)] * sample_count)
            if len(prompts) >= remaining_budget:
                break

        if not prompts:
            return []

        generations = get_batch_completion_with_probabilities(
            prompts=prompts,
            model_config=self.config.model,
            engine=self.engine,
        )

        unique = []
        seen_by_parent = {
            id(parent): {child.response for child in parent.children} for parent in current_beam
        }
        for parent, prompt, (response, probability) in zip(parents, prompts, generations):
            response = response.strip()
            seen = seen_by_parent[id(parent)]
            if not response or response in seen:
                continue
            seen.add(response)
            unique.append((parent, prompt, response, probability))

        if not unique:
            return []

        evaluation_prompts = [
            build_self_eval_prompt(prompt, response)
            for _, prompt, response, _ in unique
        ]
        confidences = get_batch_choice_a_probabilities(
            prompts=evaluation_prompts,
            model_config=self.config.model,
            top_logprobs=self.config.algo.self_eval_top_logprobs,
            engine=self.engine,
        )

        nodes = []
        lm_weight = self.config.algo.self_eval_lambda
        for (parent, _, response, probability), confidence in zip(unique, confidences):
            child = self.TreeNode(parent=parent, max_expand=max_child)
            child.response = response
            child.action = self.Prompt.extract_action(response)
            child.generation_probability = probability
            child.self_eval_confidence = confidence
            child._self_eval_log_score = combine_log_score(
                getattr(parent, "_self_eval_log_score", 0.0),
                probability,
                confidence,
                lm_weight,
            )
            child.self_eval_score = math.exp(_selection_log_score(child))
            nodes.append(child)
        return nodes

    def _execute_step(self, nodes: list[Node]) -> None:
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
            for index, (node, observation, reward, done, rdone) in enumerate(
                zip(nodes, observations, rewards, dones, replay_done)
            ):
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
        Node._reset_id_counter()
        algo = self.config.algo
        root = self.TreeNode(parent=None, max_expand=algo.max_child, env_id=env_id)
        root._self_eval_log_score = 0.0
        root.self_eval_score = 1.0

        current_beam = [root]
        executed = 0
        for step in range(algo.max_depth):
            if not current_beam or all(node.is_terminal() for node in current_beam):
                break
            remaining_budget = algo.max_simulations - executed
            if remaining_budget <= 0:
                break

            new_nodes = self._generate_candidates(current_beam, remaining_budget)
            if not new_nodes:
                break
            self._execute_step(new_nodes)
            executed += len(new_nodes)

            candidates = [node for node in current_beam if node.is_terminal()]
            candidates.extend(new_nodes)
            temperature = algo.self_eval_temperature * (
                algo.self_eval_temperature_decay**step
            )
            selected = select_stochastic_beam(
                candidates,
                beam_size=algo.beam_size,
                temperature=temperature,
                rng=self._rng,
            )

            current_beam = selected

        return root
