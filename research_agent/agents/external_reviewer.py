"""
external_reviewer -- LLM 回答质量审查

职责：判断回答作为最终输出是否足够好（完整性、清晰度、是否偏离问题）。
设计意图：
  接在 citation_validator 之后，避免重复审同一件事。
  Citation validator 检查"证据是否支撑"，external reviewer 检查"回答是否有用"。
  reviewer 只返回 pass/fail + 反馈，不改写答案——修订统一由 generate_node 处理。
  这是多 Agent 协作的核心体现：每个 Agent 只负责一个审查维度。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from research_agent.core.answer import Citation, build_context
from research_agent.core.llm_client import generate_chat_completion
from research_agent.core.query import RetrievedChunk


@dataclass(frozen=True)
class ExternalReviewResult:
    """外部审查节点的输出接口。"""
    passed: bool
    feedback: str
    raw_output: str


def build_external_review_messages(
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
    citations: list[Citation],
) -> list[dict[str, str]]:
    """构建回答质量审查 prompt。"""
    context = build_context(chunks=chunks, citations=citations)
    system_prompt = (
        "You are an external reviewer for a research assistant agent. "
        "Review whether the answer adequately addresses the user's question, "
        "is clear, concise, and does not miss important points available in the context. "
        "Do not rewrite the answer. Return only valid JSON."
    )
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Context available to the answer writer:\n{context}\n\n"
        f"Answer to review:\n{answer}\n\n"
        "Return JSON with exactly these keys:\n"
        '- "passed": boolean\n'
        '- "feedback": string\n\n'
        "Pass the answer if it is a useful, direct, and sufficiently complete response. "
        "Do not fail it just because it is concise. "
        "Set passed=false if the answer fails to address the question, omits an important "
        "point from the context, is confusing, overstates the evidence, or needs a clear "
        "revision before being shown to the user. When failed, feedback should briefly "
        "explain how the writer should revise it."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def extract_json_object(text: str) -> str:
    """从模型输出中提取 JSON 对象。"""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("External reviewer output did not contain a JSON object.")
    return match.group(0)


def parse_external_review_result(raw_output: str) -> ExternalReviewResult:
    """解析 reviewer 输出；解析失败按质量失败处理。"""
    try:
        data: dict[str, Any] = json.loads(extract_json_object(raw_output))
    except (json.JSONDecodeError, ValueError) as exc:
        return ExternalReviewResult(
            passed=False,
            feedback=f"external reviewer 输出无法解析：{exc}",
            raw_output=raw_output,
        )

    passed = data.get("passed")
    feedback = data.get("feedback", "")
    if not isinstance(passed, bool):
        return ExternalReviewResult(
            passed=False,
            feedback="external reviewer 输出缺少布尔字段 passed。",
            raw_output=raw_output,
        )
    if not isinstance(feedback, str):
        return ExternalReviewResult(
            passed=False,
            feedback="external reviewer 输出字段 feedback 不是字符串。",
            raw_output=raw_output,
        )

    if not passed and not feedback.strip():
        feedback = "external reviewer 判断未通过，但没有给出具体原因。"

    return ExternalReviewResult(
        passed=passed,
        feedback=feedback.strip(),
        raw_output=raw_output,
    )


def review_answer_quality(
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
    citations: list[Citation],
) -> ExternalReviewResult:
    """调用 LLM 审查回答质量，不改写答案。"""
    messages = build_external_review_messages(
        question=question, answer=answer, chunks=chunks, citations=citations,
    )
    raw_output = generate_chat_completion(messages=messages, temperature=0)
    return parse_external_review_result(raw_output)
