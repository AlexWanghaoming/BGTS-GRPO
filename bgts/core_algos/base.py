from typing import Any, Optional, Union
from abc import ABC, abstractmethod


class BaseEnv(ABC):
    def __init__(self, env_path: str, batch_size: int = 1):
        self.env_path: str = env_path
        self.batch_size: int = batch_size

    @abstractmethod
    def step(self, actions: list[str]) -> tuple[list[str], list[float], list[bool]]:
        pass
    
    @abstractmethod
    def reset(self) -> tuple[list[str], dict]:
        pass
    
    @abstractmethod
    def get_state(self, index: int) -> Any:
        pass

    @abstractmethod
    def set_states(self, states: list[Any]) -> Any:
        pass
    
    @abstractmethod
    def close(self) -> None:
        pass


class Node(ABC):
    _id_counter = 0  # Class-level counter for unique IDs

    def __init__(self, parent: Optional["Node"], max_expand: int, env_id: Optional[str] = None):
        self.id: int = Node._get_next_id()
        self.parent: Optional["Node"] = parent
        self.env_id: str = env_id if env_id is not None else ''
        self.ob: str = ''
        self.name: str = ''
        self.depth: int = 0

        if self.parent is not None:
            self.parent.children.append(self)
            self.env_id = self.parent.env_id
            self.ob = self.parent.ob
            self.name = self.parent.name
            self.depth = self.parent.depth + 1

        self.children: list["Node"] = []
        self.max_expand: int = max_expand
        self.visits: int = 0
        self.q_value: float = 0.0
        self.reward: list[float] = []
        self.step_cost: list[float] = []
        self.terminal: bool = False
        self.can_expand: bool = True

        self.response: Optional[str] = None
        self.action: Optional[str] = None
        self.execute_result: Optional[str] = None
        self.stop_reason: Optional[str] = None
        self.state: Optional[dict] = None

        assert self.env_id, "Root node must have an env_id"

    @classmethod
    def _get_next_id(cls) -> int:
        cls._id_counter += 1
        return cls._id_counter

    @classmethod
    def _reset_id_counter(cls) -> None:
        cls._id_counter = 0

    def is_terminal(self) -> bool:
        return self.terminal

    def fully_expanded(self) -> bool:
        return not self.can_expand or len(self.children) >= self.max_expand

    def close_expand(self) -> None:
        self.can_expand = False

    def update_value(self) -> None:
        if self.reward and self.step_cost:
            self.q_value += self.reward[-1]

    def history(self) -> list[tuple[str, str]]:
        node_trail = self.trail()
        history = []
        for node in node_trail[1:]:
            history.append((node.response, node.execute_result))
        return history
    
    def action_history(self) -> list[str]:
        node_trail = self.trail()
        action_history = []

        for node in node_trail[1:]:
            action_history.append(node.action)

        return action_history

    def trail(self) -> list["Node"]:
        nodes = []
        node = self
        while node:
            nodes.append(node)
            node = node.parent
        nodes.reverse()

        return nodes

    def node_value(self) -> float:
        value = self.q_value / self.visits if self.visits else float('-inf')
        return value

    def mark_terminal(self, reason: str) -> None:
        self.terminal = True
        self.stop_reason = reason

    def check_and_mark_termination(
        self,
        done: bool,
        error_ob: str,
        max_depth: int,
        consecutive_errors: int = 0,
    ) -> tuple[bool, int]:
        """检查并标记终止状态，返回 (是否终止, 更新后的连续错误数)"""
        new_errors = consecutive_errors + 1 if self.execute_result == error_ob else 0

        if done:
            self.mark_terminal("complete")
            return True, new_errors
        if new_errors >= 3:
            self.mark_terminal("3 errors")
            return True, new_errors
        if self.parent is not None and self.response == self.parent.response:
            self.mark_terminal("duplicate response")
            return True, new_errors
        if self.depth >= max_depth:
            self.mark_terminal("reach max depth")
            return True, new_errors
        return False, new_errors

    @abstractmethod
    def create_env(self, batch_size: int=1) -> BaseEnv:
        pass
        
    
class BasePrompt(ABC):
    def __init__(
        self, 
        env_path: str, 
        task: str, 
        history: Optional[list[tuple[str, str]]] = None, 
        few_shot: bool = False
    ):
        self.env_path = env_path
        self.task = task
        self.history = history if history is not None else list()

    @abstractmethod
    def __str__(self) -> str:
        pass
    
    @staticmethod
    @abstractmethod
    def extract_action(response: str) -> str:
        pass

    def update(self, action: str, result: str) -> None:
        pass

