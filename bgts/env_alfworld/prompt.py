import os
import json
from typing import List, Optional, Tuple

from ..core_algos import BasePrompt

current_dir = os.path.dirname(os.path.abspath(__file__))
PROMPT_FILE = 'fewshot_content.json'
with open(os.path.join(current_dir, PROMPT_FILE), 'r') as f:
    d = json.load(f)

# alfworld环境中的错误信息
# 仅作提示，无法修改
alfworld_error_ob = "Nothing happens."

PREFIXES = {
    'pick_and_place': 'put',
    'pick_clean_then_place': 'clean',
    'pick_heat_then_place': 'heat',
    'pick_cool_then_place': 'cool',
    'look_at_obj': 'examine',
    'pick_two_obj': 'puttwo'
}

class AlfWorldPrompt(BasePrompt):
    def __init__(
            self, 
            env_path:str, 
            task: str, 
            history: Optional[List[Tuple[str, str]]] = None, 
            few_shot: bool = False
        ):
        
        super().__init__(env_path, task, history, few_shot)

        self.base_prompt = ''
        if few_shot:
            assert self.env_path is not None, "Few shot needs env type."

            for i, (k, v) in enumerate(PREFIXES.items()):
                if k in self.env_path:
                    self.base_prompt = 'Interact with a household to solve a task. Here are two examples.\n' + d[
                        f'react_{v}_1'] + d[f'react_{v}_0']
                    self.base_prompt += 'Here is the task:\n'
                    break
            else:
                raise TypeError("No such env type.")
            

    MAX_PROMPT_CHARS = 24000

    def __str__(self) -> str:

        prompt = self.base_prompt + self.task + "\n"

        temp_history = []

        for action, result in reversed(self.history):
            hist_pair = f"{action}\n{result}\n"
            temp_history.insert(0, hist_pair)
            if len(prompt + ''.join(temp_history)) > self.MAX_PROMPT_CHARS:
                temp_history.pop(0)
                break

        prompt += ''.join(temp_history)

        return prompt

    @staticmethod
    def extract_action(response: str) -> str:

        action = response.split('> ')[-1]

        if action.endswith(" <"):
            action = action[:-len(" <")]

        return action

    def update(self, action: str, result: str) -> None:
        self.history.append((action, result))
