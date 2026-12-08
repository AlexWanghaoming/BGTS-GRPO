"""Matched ALFWorld rollout experiment; original algorithm entry points are unchanged.

Each newly expanded child receives a complete policy rollout. Every rollout ends
at environment termination, three consecutive invalid actions, or the depth bound.
CoAT adds associative memory and heuristic UCT values throughout the rollout.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import random
import traceback

from omegaconf import OmegaConf

from .coat import CoAT
from .configs import Config
from .llm_api import get_batch_completion
from .mcts import MCTS, Node, serialize_node


class RolloutSearch(CoAT):
    """Shared simulation protocol, with algorithm-specific selection and expansion."""
    def __init__(self, config, algorithm):
        super().__init__(config)
        self.algorithm = algorithm
        self.rollouts = 0
        self.env_actions = 0

    def generation_prompt(self, node):
        if self.algorithm == 'coat':
            return self._generation_prompt(node)
        instruction = (
            "\nReturn only the next environment action, prefixed with '> '.\n"
            if self.config.method.env_name == 'alfworld' else
            "\nReturn only the next environment action as 'Action: search[...]', "
            "'Action: click[...]', or 'Action: think[...]'.\n"
        )
        return str(self.Prompt(env_path=node.env_id, task=node.ob, history=node.history(),
                               few_shot=self.config.algo.use_fewshot)) + instruction

    def propose(self, parent, count):
        """Same response novelty/retry policy for all three search algorithms."""
        prompt = self.generation_prompt(parent)
        seen = {c.response for c in parent.children}
        children = []
        for _ in range(self.config.algo.max_child * 3):
            missing = min(count - len(children), parent.max_expand - len(parent.children))
            if missing <= 0:
                break
            responses = get_batch_completion([prompt] * missing, self.config.model)
            for raw in responses:
                response = raw.strip()
                if not response or response in seen:
                    continue
                action = self.Prompt.extract_action(response).strip()
                if not action:
                    continue
                seen.add(response)
                child = self.TreeNode(parent=parent, max_expand=parent.max_expand)
                child.response, child.action = response, action
                child.coat_generation_prompt = prompt
                children.append(child)
        if len(children) < count and len(parent.children) < parent.max_expand:
            parent.close_expand()
        return children

    def simulate_rollouts(self, starts):
        """One full rollout per input child, never a single-step budget cutoff."""
        env, _, replay_done = self.prepare_env(starts)
        nodes = list(starts)
        active = [True] * len(nodes)
        try:
            if any(replay_done):
                raise RuntimeError('Selected prefix terminated during replay')
            while any(active):
                observations, rewards, dones = env.step([
                    node.action if active[i] else 'look' for i, node in enumerate(nodes)])
                executed = []
                for i, node in enumerate(nodes):
                    if not active[i]:
                        continue
                    self.env_actions += 1
                    node.execute_result = observations[i]
                    node.state = env.get_state(i)
                    node.coat_env_reward = float(rewards[i])
                    node._consecutive_errors = (
                        getattr(node.parent, '_consecutive_errors', 0) + 1
                        if observations[i] == self.error_ob else 0)
                    if dones[i]:
                        node.mark_terminal('complete')
                    elif node._consecutive_errors >= 3:
                        node.mark_terminal('3 errors')
                    elif node.depth >= self.config.algo.max_depth:
                        node.mark_terminal('reach max depth')
                    executed.append(node)
                    if node.is_terminal():
                        active[i] = False
                        self.back_propagate(node, float(rewards[i]))
                        self.rollouts += 1
                if self.algorithm == 'coat':
                    self._associate_and_evaluate(executed)
                    for node in executed:
                        self._backpropagate_values(node.parent, [node.coat_value])
                indices = [i for i, enabled in enumerate(active) if enabled]
                prompts = [self.generation_prompt(nodes[i]) for i in indices]
                responses = get_batch_completion(prompts, self.config.model) if indices else []
                for i, prompt, raw in zip(indices, prompts, responses):
                    child = self.TreeNode(parent=nodes[i], max_expand=self.config.algo.max_child)
                    child.response = raw.strip()
                    child.action = self.Prompt.extract_action(child.response).strip()
                    child.coat_generation_prompt = prompt
                    nodes[i] = child
        finally:
            env.close()

    def live(self, node):
        if node.is_terminal():
            return False
        if not node.fully_expanded():
            return True
        return any(self.live(child) for child in node.children)

    def select_uct(self, node):
        while node.fully_expanded():
            candidates = [child for child in node.children if self.live(child)]
            if not candidates:
                return None
            if self.algorithm == 'coat':
                scores = [child.coat_value + self.config.algo.coat_exploration_weight * math.sqrt(
                    math.log(max(1, node.coat_visits)) / child.coat_visits) for child in candidates]
            else:
                scores = [child.q_value / child.visits + 1.4 * math.sqrt(
                    math.log(max(1, node.visits)) / child.visits) for child in candidates]
            best = max(scores)
            node = random.choice([child for child, score in zip(candidates, scores) if score == best])
        return node

    def run(self, env_id):
        Node._reset_id_counter()
        root = self.TreeNode(parent=None, max_expand=self.config.algo.max_child, env_id=env_id)
        root.coat_value, root.coat_visits = 0., 0
        budget = self.config.algo.max_simulations
        beam = [root]
        while self.rollouts < budget:
            if self.algorithm == 'beam_search':
                if not beam:
                    break
                starts, expanded = [], []
                for parent in beam:
                    if not parent.is_terminal():
                        slots = min(parent.max_expand - len(parent.children), budget - self.rollouts - len(starts))
                        if slots > 0 and not parent.fully_expanded():
                            starts.extend(self.propose(parent, slots))
                        expanded.extend(parent.children)
                if starts:
                    self.simulate_rollouts(starts)
                # Preserve BGTS SAV ranking; finished states cannot occupy active slots.
                beam = sorted((node for node in expanded if self.live(node)),
                              key=lambda node: node.node_value(), reverse=True)[:self.config.algo.beam_size]
            else:
                parent = self.select_uct(root)
                if parent is None:
                    break
                count = 1 if self.algorithm == 'mcts' else parent.max_expand - len(parent.children)
                count = min(count, budget - self.rollouts)
                starts = self.propose(parent, count)
                if starts:
                    self.simulate_rollouts(starts)
        assert self.rollouts == len(root.reward) <= budget
        return root


def collect_one(task):
    path, algorithm, settings, *variants = task
    variant = variants[0] if variants else 'baseline'
    try:
        config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Config), settings))
        random.seed(int(hashlib.sha256(path.encode()).hexdigest()[:16], 16))
        if variant == 'milestone_diverse':
            if algorithm != 'beam_search':
                raise ValueError('BGTS variants cannot change MCTS or CoAT')
            from .budgeted_beam import BudgetedBeamSearch
            solver = BudgetedBeamSearch(config)
        elif variant == 'baseline':
            solver = RolloutSearch(config, algorithm)
        else:
            raise ValueError(f'Unknown BGTS variant: {variant}')
        root = solver.run(path)
        nodes = serialize_node(root)
        assert len(nodes) - 1 == solver.env_actions
        assert all(node['reward'] for node in nodes), 'Unevaluated node'
        assert all(node['terminal'] for node in nodes if not node['children_ids']), 'Unfinished leaf'
        return {'path': path, 'node': nodes, 'comparison': {
            'algorithm': algorithm, 'rollout_budget': config.algo.max_simulations,
            'completed_rollouts': solver.rollouts, 'env_actions': solver.env_actions,
            'early_exhaustion': solver.rollouts < config.algo.max_simulations,
            'bgts_variant': variant,
            'milestone_expansions': getattr(solver, 'milestone_expansions', 0),
            'frontier_recoveries': getattr(solver, 'frontier_recoveries', 0)}}
    except Exception:
        return {'path': path, '_error': traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--algorithm', choices=['coat', 'beam_search', 'mcts'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--bgts-variant', choices=['baseline', 'milestone_diverse'], default='baseline')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    paths = manifest['tasks'][:args.limit] if args.limit else manifest['tasks']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if args.output.exists():
        seen = {json.loads(line)['path'] for line in args.output.open() if line.strip()}
    if args.algorithm != 'beam_search' and args.bgts_variant != 'baseline':
        parser.error('--bgts-variant only applies to beam_search')
    tasks = [(path, args.algorithm, manifest['config'], args.bgts_variant) for path in paths if path not in seen]
    with args.output.open('a') as stream, args.output.with_suffix('.errors.jsonl').open('a') as errors:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(collect_one, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                result = future.result()
                target = errors if '_error' in result else stream
                target.write(json.dumps(result, ensure_ascii=False) + '\n')
                target.flush()
                print(json.dumps({'done': index, 'total': len(tasks), 'path': result['path'],
                                  'error': result.get('_error'), **result.get('comparison', {})}), flush=True)


if __name__ == '__main__':
    main()
