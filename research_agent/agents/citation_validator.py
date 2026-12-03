"""
citation_validator -- LLM 证据支撑验证

职责：用 LLM 判断回答中的每个论断是否真的被检索到的证据支撑。
设计意图：
  规则审查（review_node）只能检查引用标签格式是否合法，
  但无法判断"某个结论是否真的被原文支持"——这需要语义理解，所以交给 LLM。
  validator 只消费现有证据，不允许自己补充新资料。
  输出要求 JSON 结构化，解析失败按质量失败处理——错误传播链设计。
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
class CitationValidationResult:
    """证据验证节点的输出接口，供 LangGraph State 继续路由。"""
    passed: bool
    feedback: str
    raw_output: str


def build_validation_messages(
    answer: str,
    chunks: list[RetrievedChunk],
    citations: list[Citation],
) -> list[dict[str, str]]:
    """构建证据验证 prompt。"""
    context = build_context(chunks=chunks, citations=citations)
    system_prompt = (
        "You are a strict citation validator for a RAG system. "
        "Check whether the answer is fully supported by the provided context. "
        "Do not use outside knowledge. Return only valid JSON."
    )
    user_prompt = (
        f"Context:\n{context}\n\n"
        f"Answer to validate:\n{answer}\n\n"
        "Return JSON with exactly these keys:\n"
        '- "passed": boolean\n'
        '- "feedback": string\n\n'
        "Set passed=false if any important claim in the answer is unsupported, "
        "contradicts the context, or cites evidence that does not support it. "
        "When failed, feedback should briefly explain what needs revision."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def extract_json_object(text: str) -> str:
    """从模型输出中提取 JSON 对象（兼容 markdown fence 包裹）。"""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("Validator output did not contain a JSON object.")
    return match.group(0)


def parse_validation_result(raw_output: str) -> CitationValidationResult:
    """解析 validator 输出；解析失败按质量失败处理。"""
    try:
        data: dict[str, Any] = json.loads(extract_json_object(raw_output))
    except (json.JSONDecodeError, ValueError) as exc:
        return CitationValidationResult(
            passed=False,
            feedback=f"citation validator 输出无法解析：{exc}",
            raw_output=raw_output,
        )

    passed = data.get("passed")
    feedback = data.get("feedback", "")
    if not isinstance(passed, bool):
        return CitationValidationResult(
            passed=False,
            feedback="citation validator 输出缺少布尔字段 passed。",
            raw_output=raw_output,
        )
    if not isinstance(feedback, str):
        return CitationValidationResult(
            passed=False,
            feedback="citation validator 输出字段 feedback 不是字符串。",
            raw_output=raw_output,
        )

    if not passed and not feedback.strip():
        feedback = "citation validator 判断未通过，但没有给出具体原因。"

    return CitationValidationResult(
        passed=passed,
        feedback=feedback.strip(),
        raw_output=raw_output,
    )


def validate_answer_citations(
    answer: str,
    chunks: list[RetrievedChunk],
    citations: list[Citation],
) -> CitationValidationResult:
    """调用 LLM 验证回答是否被证据支撑。"""
    messages = build_validation_messages(
        answer=answer, chunks=chunks, citations=citations,
    )
    raw_output = generate_chat_completion(messages=messages, temperature=0)
    return parse_validation_result(raw_output)
