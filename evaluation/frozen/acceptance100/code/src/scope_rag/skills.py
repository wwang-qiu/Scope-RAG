"""热加载项目自有Skill目录；只引用已注册工具，不执行外部脚本或任意Python。"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from scope_rag.tools.registry import SCHEMAS


class Skill(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(pattern=r"^[a-z_]{1,40}$")
    description: str = Field(min_length=1, max_length=500)
    tools: list[str] = Field(min_length=1, max_length=4)


# 功能：每次请求重新读取本地Skill清单，增加合法文件后无需重启服务。
def load_skills(directory: Path):
    skills = []
    for path in sorted(directory.glob("*.json"))[:20]:
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Skill路径越界")
        skill = Skill.model_validate(json.loads(path.read_text("utf-8")), strict=True)
        if any(name not in SCHEMAS for name in skill.tools):
            raise ValueError("Skill引用未注册工具")
        if any(old.name == skill.name for old in skills):
            raise ValueError("Skill名称重复")
        skills.append(skill)
    return skills
