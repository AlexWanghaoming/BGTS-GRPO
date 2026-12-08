import os
from typing import Optional

from ..core_algos import BasePrompt

current_dir = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(current_dir, "./base_prompt.txt"), 'r') as f:
    BASE_PROMPT = f.read()
webshop_error_ob = 'Invalid action!'

class WebShopPrompt(BasePrompt):
    def __init__(
        self, 
        env_path: str, 
        task: str, 
        history: Optional[list[tuple[str, str]]] = None, 
        few_shot: bool = False
    ):
        
        super().__init__(env_path, task, history, few_shot)
        
        self.base_prompt = BASE_PROMPT

    def __str__(self) -> str:
        
        prompt = self.base_prompt + f"Instruction:  \n\"\"\"\n{self.task}\n\"\"\"" + "\n"

        # 初始化一个临时变量存储拼接的问答对
        temp_qa = []

        # 遍历历史问答对，并从后往前拼接以确保优先保留最新的问答对
        for action, result in reversed(self.history):
            # 构造单个问答对的字符串
            qa_pair = f'\n{action}\nObservation: \n\"\"\"{result}\n\"\"\"'
            # 将当前问答对插入到临时列表的开头
            temp_qa.insert(0, qa_pair)
            # 检查总长度是否超过限制
            if len(prompt + ''.join(temp_qa)) > 6144:
                # 如果超过限制，移除最早的一个问答对
                temp_qa.pop(0)

                # 并直接返回
                break

        # 将符合条件的问答对拼接到 prompt 中
        prompt += ''.join(temp_qa)

        return prompt

    @staticmethod
    def extract_action(response: str) -> str:

        action = response.split('Action: ')[-1]
        if action.endswith(" <"):
            action = action[:-len(" <")]

        return action

    def update(self, action, result) -> None:
        # self.history['qa'].append([action, result])
        self.history.append((action, result))

