"""
query_planner -- LLM 把领域描述拆解成搜索词

[DEPRECATED spec-005] 本模块不再被 /search 调用。spec-005 起 /search 改用 OpenAlex
  单源检索（title_and_abstract.search + concepts filter），不再需要 LLM 拆词。
  文件保留一版便于回退；如需重新启用，在 search_engine.search_topic 中接入。

职责：用户输入一句话领域描述（如"AI Agent 系统"），LLM 拆解成
  经典/热点/最新三组搜索词，供 search_engine 分别喂给 arXiv / Semantic Scholar。
设计意图：
  直接拿用户原话去搜，召回质量差且覆盖面窄（用户的表达往往是中文口语化描述，
  论文数据库要英文关键词才搜得准）。让 LLM 先做一次"研究领域 → 检索词"的
  翻译/拆解，再分发到经典（里程碑工作）/热点（近两年高引）/最新（半年内）
  三个子查询，比单一查询的召回更全面。
  Prompt 强制要求 JSON 输出，方便程序直接解析，不依赖额外的输出格式约定。
"""

from __future__ import annotations

import json

from research_agent.core.llm_client import generate_chat_completion

PLANNER_SYSTEM_PROMPT = """你是一个学术检索助手。用户会给你一个研究领域或主题描述（可能是中文）。
你需要把它拆解成适合在 arXiv 和 Semantic Scholar 上检索的英文搜索词，分为三组：
- classic: 2-3 个用于检索该领域经典/里程碑论文的搜索词（偏向基础概念、奠基性工作）
- trending: 2-3 个用于检索近两年热门方向的搜索词（偏向当前研究热点）
- latest: 2-3 个用于检索最新工作的搜索词（偏向具体技术名词，便于检索最新论文）

只返回 JSON，格式如下，不要任何额外说明文字：
{"classic": ["term1", "term2"], "trending": ["term1", "term2"], "latest": ["term1", "term2"]}
"""


def plan_search_queries(topic: str) -> dict[str, list[str]]:
    """把领域描述拆解成 {"classic": [...], "trending": [...], "latest": [...]}。"""
    response = generate_chat_completion(
        messages=[
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": topic},
        ],
        temperature=0.2,
    )

    # LLM 有时会把 JSON 包在 ```json ... ``` 里，先剥掉 markdown 代码块
    text = response.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[len("json"):]

    try:
        plan = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Query planner returned invalid JSON: {response}") from exc

    return {
        "classic": list(plan.get("classic", [])) or [topic],
        "trending": list(plan.get("trending", [])) or [topic],
        "latest": list(plan.get("latest", [])) or [topic],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Plan search queries for a research topic.")
    parser.add_argument("topic", help="Research topic description")
    args = parser.parse_args()

    print(json.dumps(plan_search_queries(args.topic), ensure_ascii=False, indent=2))
