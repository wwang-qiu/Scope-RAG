"""基础环境配置。"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "Scope-RAG"
    environment: str = "development"

    # 功能：读取应用名称和运行环境。
    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_name=os.getenv("SCOPE_RAG_APP_NAME", "Scope-RAG"),
            environment=os.getenv("SCOPE_RAG_ENV", "development"),
        )
