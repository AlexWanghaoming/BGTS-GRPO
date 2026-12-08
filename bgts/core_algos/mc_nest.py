"""MC-NEST selection/value rules with an explicit environment-rollout adapter.

Rabby et al., arXiv:2411.15645; upstream corei5/MC_NEST.
Math answer refinement becomes critique/refinement of a proposed next action.
Only observed environment returns populate Node.reward and GRPO labels.
"""
from collections import deque
from dataclasses import replace
import json
import math
import random
import re

from .llm_api import get_batch_completion
from .mcts import MCTS, Node


_SCORE_FORMAT = {
    'type': 'json_schema',
    'json_schema': {'name': 'mc_nest_score', 'strict': True, 'schema': {
        'type': 'object', 'properties': {'score': {'type': 'integer', 'minimum': -100, 'maximum': 100}},
        'required': ['score'], 'additionalProperties': False}},
}


def parse_score(text):
    """Accept a strict integer or structured score; never substitute zero on failure."""
    value = text.strip()
    if re.fullmatch(r'-?\d+', value):
        score = int(value)
    else:
        score = json.loads(value)['score']
    if type(score) is not int or not -100 <= score <= 100:
        raise ValueError('MC-NEST score must be an integer in [-100,100]')
    return score


def pessimistic_quality(samples):
    if not samples:
        raise ValueError('MC-NEST requires reward samples')
    return (min(samples) + sum(samples) / len(samples)) / 2


def select_index(scores, policy, rng):
    """Paper's uniform prior over candidates; stable handling of signed scores."""
    if not scores or not all(math.isfinite(score) for score in scores):
        raise ValueError('Selection requires finite scores')
    count = len(scores)
    if policy == 'greedy':
        # Adding the same 1/count to every score cannot change its argmax.
        return max(range(count), key=lambda i: scores[i] + 1 / count)
    if policy == 'importance':
        # Original scores may be negative. Shift only when necessary; uniform
        # fallback for an all-zero vector, rather than invalid random.choices.
        offset = min(0., min(scores))
        weights = [(score - offset) / count for score in scores]
        return rng.choices(range(count), weights=weights, k=1)[0] if sum(weights) else rng.randrange(count)
    if policy == 'pairwise':
        pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
        weights = [abs(scores[i] - scores[j]) / count ** 2 for i, j in pairs]
        if not pairs or not sum(weights):
            return rng.randrange(count)
        i, j = rng.choices(pairs, weights=weights, k=1)[0]
        return i if scores[i] >= scores[j] else j
    raise ValueError(f'Unknown MC-NEST policy: {policy}')


class MCNEST(MCTS):
    def __init__(self, config, engine=None):
        super().__init__(config, engine)
        algo = config.algo
        if algo.mc_nest_policy not in ('greedy', 'importance', 'pairwise'):
            raise ValueError('Unsupported MC-NEST policy')
        if algo.mc_nest_initialization not in ('zero_shot', 'dummy'):
            raise ValueError('Unsupported MC-NEST initialization')
        if min(algo.max_simulations, algo.max_child, algo.max_depth, algo.mc_nest_aux_max_tokens) <= 0:
            raise ValueError('MC-NEST budgets/depth/token limits must be positive')
        if not math.isfinite(algo.mc_nest_exploration) or algo.mc_nest_exploration < 0:
            raise ValueError('Invalid MC-NEST exploration coefficient')
        if not math.isfinite(algo.mc_nest_epsilon) or algo.mc_nest_epsilon <= 0:
            raise ValueError('MC-NEST epsilon must be positive')
        if not -100 <= algo.mc_nest_reward_limit <= 100 or not 0 <= algo.mc_nest_reward_penalty <= 200:
            raise ValueError('Invalid MC-NEST reward penalty settings')
        auxiliary = config.mc_nest_model if config.mc_nest_model.model_name else config.model
        self.aux_engine = None if config.mc_nest_model.model_name else engine
        self.aux_model = replace(auxiliary, stop=None, max_tokens=algo.mc_nest_aux_max_tokens)
        self.eval_model = replace(self.aux_model, temperature=0.)
        self.rng = random.Random(algo.mc_nest_seed)
        self.completed_rollouts = 0
        self.selection_fallbacks = 0

    def _base_prompt(self, node):
        return str(self.Prompt(env_path=node.env_id, task=node.ob, history=node.history(),
                               few_shot=self.config.algo.use_fewshot))

    def _action_instruction(self):
        if self.config.method.env_name == 'alfworld':
            return "Return only the next environment action prefixed with '> '."
        return "Return only the next action as 'Action: search[...]', 'Action: click[...]', or 'Action: think[...]'."

    def _refinement_prompt(self, node):
        cached = getattr(node, '_mc_nest_refinement_prompt', None)
        if cached is not None:
            return cached
        context = self._base_prompt(node)
        if node.parent is None and self.config.algo.mc_nest_initialization == 'dummy':
            draft = "I don't know."
        else:
            draft = get_batch_completion([context + '\n' + self._action_instruction()],
                                         self.config.model, self.engine)[0].strip()
        critique_prompt = (
            'Critique the proposed NEXT action using only the observed task/history. '
            'Identify invalid actions or missing preconditions; do not invent observations, '
            'object locations or product IDs. Give concise advice, not an executed action.\n'
            + context + '\nProposed next action:\n' + draft)
        critique = get_batch_completion([critique_prompt], self.aux_model, self.aux_engine)[0].strip()
        prompt = (context + '\nUnexecuted draft:\n' + draft + '\nCritique:\n' + critique
                  + '\nRefine the draft for this SAME observed state. ' + self._action_instruction())
        node.mc_nest_draft, node.mc_nest_critique = draft, critique
        # A fixed proposal/critique per state makes all sibling generation inputs
        # identical, including the continuation generated inside a full rollout.
        node._mc_nest_refinement_prompt = prompt
        return prompt

    def _evaluate(self, node):
        prompt = (
            'Strictly evaluate current observed trajectory/state quality toward the task, '
            'not a hypothetical future success. Return JSON {"score": integer} with score '
            'between -100 and 100. Reserve scores above 95 for conclusively demonstrated '
            'completion. No explanation.\n' + self._base_prompt(node))
        last_error = None
        for _ in range(3):
            raw = get_batch_completion([prompt], self.eval_model, self.aux_engine,
                                      response_format=_SCORE_FORMAT if self.aux_engine is None else None)[0]
            try:
                reward = parse_score(raw)
                break
            except (ValueError, KeyError, TypeError) as error:
                last_error = error
        else:
            raise ValueError('MC-NEST evaluator failed three times') from last_error
        if reward > self.config.algo.mc_nest_reward_limit:
            reward -= self.config.algo.mc_nest_reward_penalty
        samples = getattr(node, 'mc_nest_rewards', [])
        samples.append(reward)
        node.mc_nest_rewards = samples
        node.mc_nest_q = pessimistic_quality(samples)
        node.mc_nest_visits = getattr(node, 'mc_nest_visits', 0) + 1

    @staticmethod
    def _backup_quality(node):
        parent = node.parent
        while parent is not None:
            best = max(child.mc_nest_q for child in parent.children if hasattr(child, 'mc_nest_q'))
            parent.mc_nest_q = (getattr(parent, 'mc_nest_q', 0.) + best) / 2
            parent.mc_nest_visits = getattr(parent, 'mc_nest_visits', 0) + 1
            parent = parent.parent

    def select(self, root):
        structural, preferred = [], []
        queue = deque([root])
        while queue:
            node = queue.popleft()
            queue.extend(node.children)
            if node.is_terminal() or node.depth >= self.config.algo.max_depth or node.fully_expanded():
                continue
            structural.append(node)
            # Upstream code uses strict >; paper prose is inconsistent about >=.
            if not any(getattr(child, 'mc_nest_q', -math.inf) > node.mc_nest_q for child in node.children):
                preferred.append(node)
        if not structural:
            return None
        if not preferred:
            # Upstream returns root even when full. Avoid exceeding child/depth
            # bounds in an environment tree; relax only the quality gate.
            self.selection_fallbacks += 1
        candidates = preferred or structural
        scores = []
        for node in candidates:
            score = 10000. if node.parent is None else node.mc_nest_q + self.config.algo.mc_nest_exploration * math.sqrt(
                math.log(getattr(node.parent, 'mc_nest_visits', 0) + 1)
                / (node.mc_nest_visits + self.config.algo.mc_nest_epsilon))
            node.mc_nest_uct = score
            scores.append(score)
        return candidates[select_index(scores, self.config.algo.mc_nest_policy, self.rng)]

    def expand(self, parent):
        prompt = self._refinement_prompt(parent)
        seen = {child.response for child in parent.children}
        for _ in range(self.config.algo.max_child * 3):
            response = get_batch_completion([prompt], self.config.model, self.engine)[0].strip()
            action = self.Prompt.extract_action(response).strip()
            if response and action and response not in seen:
                child = self.TreeNode(parent=parent, max_expand=self.config.algo.max_child)
                child.response, child.action, child.generation_prompt = response, action, prompt
                return child
        parent.close_expand()
        return None

    def _rollout(self, node):
        env, _, replay_done = self.prepare_env([node])
        try:
            if replay_done[0]:
                raise RuntimeError('MC-NEST selected prefix already terminated during replay')
            while True:
                observations, rewards, dones = env.step([node.action])
                node.execute_result, node.state = observations[0], env.get_state(0)
                node._mc_nest_errors = getattr(node.parent, '_mc_nest_errors', 0) + 1 if observations[0] == self.error_ob else 0
                if dones[0]:
                    node.mark_terminal('complete')
                elif node._mc_nest_errors >= 3:
                    node.mark_terminal('3 errors')
                elif node.depth >= self.config.algo.max_depth:
                    node.mark_terminal('reach max depth')
                self._evaluate(node)
                self._backup_quality(node)
                if node.is_terminal():
                    self.back_propagate(node, float(rewards[0]))
                    self.completed_rollouts += 1
                    return
                prompt = self._refinement_prompt(node)
                response = get_batch_completion([prompt], self.config.model, self.engine)[0].strip()
                child = self.TreeNode(parent=node, max_expand=self.config.algo.max_child)
                child.response = response
                child.action = self.Prompt.extract_action(response).strip()
                child.generation_prompt = prompt
                node = child
        finally:
            env.close()

    def run(self, env_id):
        self.completed_rollouts = self.selection_fallbacks = 0
        Node._reset_id_counter()
        root = self.TreeNode(parent=None, max_expand=self.config.algo.max_child, env_id=env_id)
        self._evaluate(root)
        while self.completed_rollouts < self.config.algo.max_simulations:
            selected = self.select(root)
            if selected is None:
                break
            self._evaluate(selected)
            child = self.expand(selected)
            if child is not None:
                self._rollout(child)
        queue = deque([root])
        best = root
        while queue:
            node = queue.popleft()
            queue.extend(node.children)
            if node.mc_nest_q > best.mc_nest_q:
                best = node
        root.mc_nest_best_node_id = best.id
        root.mc_nest_rollouts = self.completed_rollouts
        root.mc_nest_selection_fallbacks = self.selection_fallbacks
        if not root.children:
            # Do not invent an environment return when no action was executed.
            raise RuntimeError('MC-NEST produced no executable action; no rollout completed')
        return root
