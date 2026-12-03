"""
skills -- 本地 Skill 模板系统（E5）

职责：扫描 skills/ 目录下的 SKILL.md 模板（frontmatter 声明 name/description/
  input_fields，正文是带 {{占位符}} 的 prompt 模板），按名字加载、填充输入、
  调 LLM 生成结果。
设计意图：
  Skill 在这个项目里一直是"换 prompt 不换链路"的轻量概念（graph.py 里 qa/survey
  两种模式已经是这个思路），E5 把它从"写在代码里的两个 if 分支"升级成"放在
  文件系统里、可以不改代码就新增的模板"。不引入模板引擎依赖——用 {{key}} 占位符
  + str.replace 就够，模板里没有循环/条件这类复杂逻辑的需求。
  frontmatter 自己写最小解析器而不是引入 pyyaml：只需要扁平的 key: value，
  没有列表/嵌套结构，没必要为这个加一个依赖。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SKILLS_DIR = Path("skills")
_FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    input_fields: list[str]
    template: str


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """解析 `---\\nkey: value\\n---\\n正文` 格式，正文部分原样返回（不解析占位符）。"""
    match = _FRONTMATTER_PATTERN.match(raw)
    if not match:
        raise ValueError("SKILL.md is missing a valid frontmatter block (--- ... ---).")

    frontmatter_block, body = match.group(1), match.group(2)
    fields: dict[str, str] = {}
    for line in frontmatter_block.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    return fields, body.strip()


def load_skill(name: str, skills_dir: Path = DEFAULT_SKILLS_DIR) -> Skill:
    """读取 skills/{name}/SKILL.md 并解析成 Skill。"""
    skill_path = skills_dir / name / "SKILL.md"
    if not skill_path.exists():
        raise FileNotFoundError(f"Skill not found: {name} (expected {skill_path})")

    fields, template = _parse_frontmatter(skill_path.read_text(encoding="utf-8"))
    input_fields = [f.strip() for f in fields.get("input_fields", "").split(",") if f.strip()]
    return Skill(
        name=fields.get("name", name),
        description=fields.get("description", ""),
        input_fields=input_fields,
        template=template,
    )


def list_skills(skills_dir: Path = DEFAULT_SKILLS_DIR) -> list[dict[str, Any]]:
    """扫描 skills/ 下所有子目录，跳过没有 SKILL.md 或解析失败的目录。"""
    if not skills_dir.exists():
        return []

    skills: list[dict[str, Any]] = []
    for entry in sorted(skills_dir.iterdir()):
        if not entry.is_dir():
            continue
        try:
            skill = load_skill(entry.name, skills_dir)
        except (FileNotFoundError, ValueError):
            continue
        skills.append({
            "name": skill.name,
            "description": skill.description,
            "input_fields": skill.input_fields,
        })
    return skills


def render_template(template: str, inputs: dict[str, str]) -> str:
    """用 {{key}} 占位符做朴素字符串替换——模板里缺的输入字段就替换成空字符串。"""
    rendered = template
    for key, value in inputs.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    rendered = re.sub(r"\{\{\w+\}\}", "", rendered)
    return rendered


def run_skill(
    name: str,
    inputs: dict[str, str],
    skills_dir: Path = DEFAULT_SKILLS_DIR,
) -> str:
    """加载 skill、填充模板、调 LLM，返回生成结果。"""
    from research_agent.core.llm_client import generate_chat_completion

    skill = load_skill(name, skills_dir)
    prompt = render_template(skill.template, inputs)
    return generate_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    ).strip()
