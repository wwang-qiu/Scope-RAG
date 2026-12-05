"""政策问答模型返回结构；不包含服务商凭证或网络调用。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient_evidence", "needs_clarification"]
    answer: str = Field(min_length=1)
    citations: list[str]
