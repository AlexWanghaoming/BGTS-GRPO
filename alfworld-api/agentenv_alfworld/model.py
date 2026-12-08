from pydantic import BaseModel
from typing import Optional


class StepRequestBody(BaseModel):
    env_path: str
    actions: list[str]


class ResetRequestBody(BaseModel):
    env_path: str
    batch_size: int = 1
    game: Optional[int] = None
    world_type: Optional[str] = None
