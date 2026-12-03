"""
graph -- LangGraph 多 Agent 状态机编排

职责：定义 StateGraph、所有 Agent 节点、条件路由和 human-in-the-loop 机制。
设计意图：
  用 LangGraph 的 StateGraph 实现多 Agent 协作——所有节点共享一个 TypedDict 状态，
  节点之间不直接调用，而是通过往 State 写数据来传递信息。
  这是整个系统的核心编排层，串联了 5 个专职 Agent：
    Retriever → Generator → Reviewer → Citation Validator → External Reviewer

学习要点：
  - LangGraph StateGraph：节点返回 dict，自动 merge 回 State
  - 条件路由 (conditional_edges)：route 函数只选边，不修改 State
  - interrupt/resume：human_review_node 是真正的人机反馈点
  - Loop Engineering：review 失败后回 generate 修订，有三层退出保护防止无限循环
  - 错误传播链：系统错误直接抛异常，质量问题走修订流程，两类不能混
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from research_agent.core.answer import (
    Citation,
    build_citations,
    build_context,
    build_messages,
)
from research_agent.core.distillation import get_relevant_summaries
from research_agent.core.ingest import DEFAULT_COLLECTION_NAME, DEFAULT_MODEL_PATH
from research_agent.core.llm_client import generate_chat_completion
from research_agent.core.query import (
    DEFAULT_HYBRID_ALPHA,
    DEFAULT_TOP_K,
    RetrievedChunk,
    hybrid_search,
)

from .citation_validator import validate_answer_citations
from .external_reviewer import review_answer_quality


# ---------------------------------------------------------------------------
# State 定义
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    """LangGraph 节点之间共享的状态——整个 Agent 系统的数据总线。"""

    question: str
    persist_dir: str
    model_path: str
    collection_name: str
    top_k: int
    # D1：向量检索 vs BM25 在混合排序里的权重占比，前端滑块可调，默认见 query.DEFAULT_HYBRID_ALPHA
    alpha: float
    retrieved_chunks: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    review_passed: bool
    review_feedback: str
    citation_validation_passed: bool
    citation_validation_feedback: str
    citation_validation_raw: str
    external_review_passed: bool
    external_review_feedback: str
    external_review_raw: str
    revision_count: int
    max_revisions: int
    needs_human_review: bool
    human_decision: str
    human_feedback: str
    node_trace: list[str]
    # qa 或 survey——两种 Skill 共享同一套 RAG 编排，只换 prompt
    mode: str
    # Survey MVP：可复用调研 prompt preset id
    preset_id: str
    # D2 多轮对话记忆：同一个 conversation 之前几轮的 {question, answer}，
    # 只在 qa 模式首次生成时注入——survey/revision 已经有别的上下文机制，不需要叠加
    conversation_history: list[dict[str, str]]
    # 内部字段：线程 ID，用于实时追踪当前执行节点（不返回给 API）
    _thread_id: str
    # 当前执行节点名称，每个节点开头写入，前端轮询时用于驱动流程图高亮
    current_node: str


# ---------------------------------------------------------------------------
# 实时节点追踪——进程级共享，让 GET /runs/{id} 在图执行期间读到当前节点
# ---------------------------------------------------------------------------

ACTIVE_NODES: dict[str, str] = {}


def _track_node(state: AgentState, node_name: str) -> None:
    """节点函数开头调用，把当前节点名写入进程级注册表。"""
    thread_id = state.get("_thread_id", "")
    if thread_id:
        ACTIVE_NODES[thread_id] = node_name


# ---------------------------------------------------------------------------
# State ↔ dataclass 转换
# ---------------------------------------------------------------------------

def retrieved_chunk_to_dict(chunk: RetrievedChunk) -> dict[str, Any]:
    """RetrievedChunk → dict，方便 State 序列化和 checkpoint 持久化。"""
    return asdict(chunk)


def retrieved_chunk_from_dict(data: dict[str, Any]) -> RetrievedChunk:
    """dict → RetrievedChunk，供 generate_node 复用 answer.py 的 context 逻辑。"""
    return RetrievedChunk(
        text=str(data["text"]),
        source=str(data["source"]),
        page_number=int(data["page_number"]),
        chunk_id=str(data["chunk_id"]),
        distance=float(data["distance"]),
    )


def citation_to_dict(citation: Citation) -> dict[str, Any]:
    """Citation → dict。"""
    return asdict(citation)


def citation_from_dict(data: dict[str, Any]) -> Citation:
    """dict → Citation。"""
    return Citation(
        label=str(data["label"]),
        source=str(data["source"]),
        page_number=int(data["page_number"]),
        chunk_id=str(data["chunk_id"]),
    )


# ---------------------------------------------------------------------------
# Survey 模式 prompt——Skill 系统设计：共享 RAG 检索，只换 prompt 策略
# ---------------------------------------------------------------------------

def _survey_preset_instruction(preset_id: str | None) -> str:
    """Survey prompt preset 只影响输出结构，不改变 RAG 证据边界。"""
    if preset_id == "field_survey" or not preset_id:
        return (
            "请按以下结构输出：\n"
            "1. 研究概览：这个方向解决什么问题，为什么重要。\n"
            "2. 经典与里程碑论文：按时间或贡献说明关键工作。\n"
            "3. 主要技术路线：归纳不同方法路线及差异。\n"
            "4. 当前趋势：总结最近工作正在关注的问题。\n"
            "5. 挑战与未来研究机会：指出证据支持的开放问题。\n"
            "6. 参考来源：列出用到的 citation 标签和对应论文。\n"
            "如果某一部分证据不足，必须明确写「证据不足」。"
        )
    return "请生成结构化中文调研报告；如果证据不足，必须明确说明。"


def build_survey_messages(
    question: str, context: str, summary_context: str = "", preset_id: str | None = None
) -> list[dict[str, str]]:
    """构建综述生成 prompt——给定研究方向，生成结构化综述。

    summary_context（C4 分层摘要：L1 论文摘要 + L2 子领域概要）作为"已蒸馏知识"
    单独成段放在原始 chunk 之前——模型先看大方向再看细节证据，综述的整体结构
    （趋势归纳、方法分类）依赖蒸馏摘要，具体论点引用仍必须落到原始 chunk 的标签上。
    """
    system_prompt = (
        "You are a research survey writer. Based on the provided context from "
        "academic papers, generate a structured literature survey. "
        "Use citation labels like [S1], [S2] to reference sources. "
        "Do not invent citations or sources."
    )
    summary_block = (
        f"已蒸馏的背景知识（用于把握整体趋势和分类，不能直接作为引用来源）：\n{summary_context}\n\n"
        if summary_context
        else ""
    )
    user_prompt = (
        f"Research direction / topic:\n{question}\n\n"
        f"{summary_block}"
        f"Available sources（引用必须用这里的 [S1] 等标签）:\n{context}\n\n"
        f"{_survey_preset_instruction(preset_id)}\n\n"
        "Each section should cite relevant sources inline."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_survey_revision_messages(
    question: str,
    context: str,
    previous_answer: str,
    review_feedback: str,
    summary_context: str = "",
) -> list[dict[str, str]]:
    """构建综述修订 prompt。"""
    summary_block = f"已蒸馏的背景知识：\n{summary_context}\n\n" if summary_context else ""
    return [
        {
            "role": "system",
            "content": (
                "You are a research survey writer. Revise the previous survey "
                "using only the provided context. Keep citation labels like [S1]. "
                "Maintain the structured format with numbered sections."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Research direction:\n{question}\n\n"
                f"{summary_block}"
                f"Available sources:\n{context}\n\n"
                f"Previous survey:\n{previous_answer}\n\n"
                f"Review feedback:\n{review_feedback}\n\n"
                "Please return a corrected survey."
            ),
        },
    ]


# ---------------------------------------------------------------------------
# 修订 prompt
# ---------------------------------------------------------------------------

def build_revision_messages(
    question: str,
    context: str,
    previous_answer: str,
    review_feedback: str,
) -> list[dict[str, str]]:
    """构建修订 prompt——必须把上一版草稿和审查反馈一起给模型。"""
    return [
        {
            "role": "system",
            "content": (
                "You are a careful research assistant. Revise the previous answer "
                "using only the provided context. Keep citation labels like [S1] "
                "when a claim is supported by a source. Do not invent citation labels."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Context:\n{context}\n\n"
                f"Previous answer:\n{previous_answer}\n\n"
                f"Review feedback:\n{review_feedback}\n\n"
                "Please return a corrected answer."
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Agent 节点
# ---------------------------------------------------------------------------

def rewrite_query_for_retrieval(question: str, history: list[dict[str, str]]) -> str:
    """D2 补充：追问里的"它/这个/那篇"对检索器没有语义，必须先改写成独立查询。

    conversation_history 注入 generate_node 的 prompt 只解决了"模型理解指代"，
    不解决"检索器理解指代"——这是两个独立环节：检索发生在 generate 之前，
    根本看不到模型最终怎么理解这个问题。没有这一步，追问会查到和上一轮完全
    无关的文档（出现过这种情况：问"它具体在哪个基准上做实验"，检索器把"它"
    丢了，查到一堆不相关的优化论文）。只用最近两轮，避免 prompt 太长。
    """
    if not history:
        return question

    recent = history[-2:]
    history_text = "\n".join(f"Q: {t['question']}\nA: {t['answer']}" for t in recent)
    prompt = (
        f"之前的对话：\n{history_text}\n\n"
        f"用户的追问：{question}\n\n"
        "请把这个追问改写成一个完整、独立、不依赖上文指代的检索查询（用于在文档库里搜索），"
        "只输出改写后的查询本身，不要任何解释或标点修饰。如果追问本身已经完整独立，原样输出。"
    )
    try:
        rewritten = generate_chat_completion(
            messages=[{"role": "user", "content": prompt}], temperature=0.0
        ).strip()
        return rewritten or question
    except Exception:
        return question


_COMPARISON_KEYWORDS = ("对比", "区别", "相比", "比较", "异同", " vs ", " vs.", "versus")


def _is_comparison_question(question: str) -> bool:
    """规则判断够用：对比类问题几乎都带这几个词，不需要为这一步单独调 LLM。"""
    lowered = question.lower()
    return any(keyword.lower() in lowered for keyword in _COMPARISON_KEYWORDS)


def extract_comparison_entities(question: str) -> list[str]:
    """D3：从对比类问题里抽取要对比的实体名（方法/模型/论文简称）。

    识别失败或只识别出一个实体时返回空列表——调用方据此回退到普通检索，
    不强行拆分（拆分一个不存在的"对比"只会让检索变差，不如保持原样）。
    """
    prompt = (
        f"问题：{question}\n\n"
        "这个问题在对比多个方法/模型/概念。请提取出要对比的实体名称（保留原文写法，"
        "缩写就用缩写），用 JSON 数组返回，只输出数组本身，不要任何解释。"
        "如果识别不出至少两个实体，返回 []。"
    )
    try:
        response = generate_chat_completion(
            messages=[{"role": "user", "content": prompt}], temperature=0.0
        ).strip()
        if response.startswith("```"):
            response = response.split("```")[1]
            if response.startswith("json"):
                response = response[len("json"):]
        entities = json.loads(response.strip())
        if isinstance(entities, list) and len(entities) >= 2:
            return [str(entity) for entity in entities]
    except Exception:
        pass
    return []


def _retrieve_for_comparison(
    entities: list[str],
    persist_dir: Path,
    model_path: Path,
    collection_name: str,
    top_k: int,
    alpha: float = DEFAULT_HYBRID_ALPHA,
) -> list[RetrievedChunk]:
    """对每个实体单独检索再合并去重——避免检索器把两个实体的证据放在同一个
    排序队列里竞争，导致结果偏向其中证据更"显眼"的一方，另一方被挤掉。"""
    per_entity_k = max(2, top_k // len(entities))
    seen: set[tuple[str, str]] = set()
    merged: list[RetrievedChunk] = []
    for entity in entities:
        for chunk in hybrid_search(
            question=entity,
            persist_dir=persist_dir,
            model_path=model_path,
            collection_name=collection_name,
            top_k=per_entity_k,
            alpha=alpha,
        ):
            key = (chunk.source, chunk.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            merged.append(chunk)
    return merged


def retrieve_node(state: AgentState) -> dict[str, Any]:
    """检索节点：输入 question，输出 retrieved_chunks。"""
    _track_node(state, "retrieve")
    question = state["question"]
    persist_dir = Path(state["persist_dir"])
    model_path = Path(state.get("model_path", str(DEFAULT_MODEL_PATH)))
    collection_name = state.get("collection_name", DEFAULT_COLLECTION_NAME)
    top_k = int(state.get("top_k", DEFAULT_TOP_K))
    alpha = float(state.get("alpha", DEFAULT_HYBRID_ALPHA))

    # D2：qa 模式且有对话历史时，先把追问改写成独立查询再检索（仅影响检索，
    # 不影响 generate_node 看到的原始 question——回答里引用的还是用户原话）
    history = state.get("conversation_history", [])
    retrieval_query = (
        rewrite_query_for_retrieval(question, history)
        if history and state.get("mode") != "survey"
        else question
    )

    # D3：对比类问题先拆成多个实体分别检索再合并，跨文档证据更均衡
    comparison_entities = (
        extract_comparison_entities(retrieval_query)
        if _is_comparison_question(retrieval_query)
        else []
    )

    if comparison_entities:
        chunks = _retrieve_for_comparison(
            entities=comparison_entities,
            persist_dir=persist_dir,
            model_path=model_path,
            collection_name=collection_name,
            top_k=top_k,
            alpha=alpha,
        )
    else:
        # D1：向量+BM25 混合检索替代纯向量检索——论文里的方法简称/模型名等精确术语
        # 向量检索容易漏，BM25 能补上
        chunks = hybrid_search(
            question=retrieval_query,
            persist_dir=persist_dir,
            model_path=model_path,
            collection_name=collection_name,
            top_k=top_k,
            alpha=alpha,
        )

    trace_suffix = f":compare={len(comparison_entities)}" if comparison_entities else ""
    return {
        "retrieved_chunks": [retrieved_chunk_to_dict(chunk) for chunk in chunks],
        "node_trace": state.get("node_trace", []) + [f"retrieve:{len(chunks)}{trace_suffix}"],
    }


def generate_node(state: AgentState) -> dict[str, Any]:
    """生成节点：消费 retrieve_node 放进 State 的 chunks，生成或修订答案。"""
    _track_node(state, "generate")
    question = state["question"]
    chunk_dicts = state.get("retrieved_chunks", [])
    if not chunk_dicts:
        raise ValueError("generate_node requires retrieved_chunks from retrieve_node.")

    # 不调 answer.generate_answer()——它内部会再次 search_chunks，违反节点职责边界
    chunks = [retrieved_chunk_from_dict(chunk) for chunk in chunk_dicts]
    citations = build_citations(chunks)
    context = build_context(chunks=chunks, citations=citations)

    # 判断是首次生成还是修订——Loop Engineering 核心逻辑
    is_survey = state.get("mode") == "survey"
    is_revision = bool(state.get("review_feedback")) and bool(state.get("answer"))
    # E2：survey 模式额外喂入 C4 分层摘要（L1 论文摘要 + L2 子领域概要），
    # 让综述结构基于已蒸馏知识而不只是这次检索到的原始片段
    summary_context = (
        get_relevant_summaries({chunk.source for chunk in chunks}) if is_survey else ""
    )

    if is_revision:
        # survey 和 qa 的修订 prompt 不同——Skill 系统设计
        if is_survey:
            messages = build_survey_revision_messages(
                question=question,
                context=context,
                previous_answer=state["answer"],
                review_feedback=state["review_feedback"],
                summary_context=summary_context,
            )
        else:
            messages = build_revision_messages(
                question=question,
                context=context,
                previous_answer=state["answer"],
                review_feedback=state["review_feedback"],
            )
        revision_count = int(state.get("revision_count", 0)) + 1
        trace_item = f"generate:revision:{revision_count}"
    else:
        if is_survey:
            messages = build_survey_messages(
                question=question,
                context=context,
                summary_context=summary_context,
                preset_id=state.get("preset_id"),
            )
        else:
            messages = build_messages(
                question=question, context=context,
                history=state.get("conversation_history"),
            )
        revision_count = int(state.get("revision_count", 0))
        trace_item = f"generate:first:{'survey' if is_survey else 'qa'}"

    answer = generate_chat_completion(messages=messages)

    return {
        "answer": answer,
        "citations": [citation_to_dict(citation) for citation in citations],
        "revision_count": revision_count,
        "needs_human_review": False,
        "node_trace": state.get("node_trace", []) + [trace_item],
    }


def extract_citation_labels(answer: str) -> set[str]:
    """从回答中提取引用标签如 [S1]。"""
    return {match.group(1) for match in re.finditer(r"\[(S\d+)\]", answer)}


def review_node(state: AgentState) -> dict[str, Any]:
    """规则审查节点：用确定性规则检查引用格式，不调 LLM。"""
    _track_node(state, "review")
    answer = state.get("answer", "").strip()
    citations = state.get("citations", [])
    available_labels = {str(citation["label"]) for citation in citations}
    used_labels = extract_citation_labels(answer)

    feedback: list[str] = []
    if not answer:
        feedback.append("回答为空，需要生成一个基于检索证据的回答。")
    if not used_labels:
        feedback.append("回答缺少引用标签，请用 [S1] 这类标签标出证据来源。")

    unknown_labels = sorted(used_labels - available_labels)
    if unknown_labels:
        feedback.append(
            "回答引用了不存在的来源标签："
            + ", ".join(f"[{label}]" for label in unknown_labels)
            + "。只能使用 citations 中已有的标签。"
        )

    review_passed = not feedback
    return {
        "review_passed": review_passed,
        "review_feedback": "" if review_passed else " ".join(feedback),
        "node_trace": state.get("node_trace", [])
        + ["review:pass" if review_passed else "review:fail"],
    }


# ---------------------------------------------------------------------------
# 条件路由——只选边，不修改 State
# ---------------------------------------------------------------------------

def route_after_review(state: AgentState) -> str:
    """review 后三路分支：验证 / 修订 / 人工审核。"""
    if state.get("review_passed"):
        return "validate"
    revision_count = int(state.get("revision_count", 0))
    max_revisions = int(state.get("max_revisions", 2))
    if revision_count < max_revisions:
        return "retry"
    return "human_review"


def citation_validator_node(state: AgentState) -> dict[str, Any]:
    """证据验证节点：用 LLM 判断回答是否被检索证据支撑。"""
    _track_node(state, "citation_validator")
    answer = state.get("answer", "")
    chunk_dicts = state.get("retrieved_chunks", [])
    citation_dicts = state.get("citations", [])
    if not answer:
        raise ValueError("citation_validator_node requires answer from generate_node.")
    if not chunk_dicts:
        raise ValueError("citation_validator_node requires retrieved_chunks.")
    if not citation_dicts:
        raise ValueError("citation_validator_node requires citations.")

    chunks = [retrieved_chunk_from_dict(chunk) for chunk in chunk_dicts]
    citations = [citation_from_dict(citation) for citation in citation_dicts]
    result = validate_answer_citations(
        answer=answer, chunks=chunks, citations=citations,
    )

    if result.passed:
        return {
            "citation_validation_passed": True,
            "citation_validation_feedback": "",
            "citation_validation_raw": result.raw_output,
            "node_trace": state.get("node_trace", []) + ["citation_validator:pass"],
        }

    return {
        "citation_validation_passed": False,
        "citation_validation_feedback": result.feedback,
        "citation_validation_raw": result.raw_output,
        "review_feedback": f"证据验证失败：{result.feedback}",
        "node_trace": state.get("node_trace", []) + ["citation_validator:fail"],
    }


def route_after_citation_validation(state: AgentState) -> str:
    """citation validator 后路由。"""
    if state.get("citation_validation_passed"):
        return "external_review"
    revision_count = int(state.get("revision_count", 0))
    max_revisions = int(state.get("max_revisions", 2))
    if revision_count < max_revisions:
        return "retry"
    return "human_review"


def external_reviewer_node(state: AgentState) -> dict[str, Any]:
    """外部审查节点：检查回答质量和完整性。"""
    _track_node(state, "external_reviewer")
    question = state.get("question", "")
    answer = state.get("answer", "")
    chunk_dicts = state.get("retrieved_chunks", [])
    citation_dicts = state.get("citations", [])
    if not question:
        raise ValueError("external_reviewer_node requires question.")
    if not answer:
        raise ValueError("external_reviewer_node requires answer from generate_node.")
    if not chunk_dicts:
        raise ValueError("external_reviewer_node requires retrieved_chunks.")
    if not citation_dicts:
        raise ValueError("external_reviewer_node requires citations.")

    chunks = [retrieved_chunk_from_dict(chunk) for chunk in chunk_dicts]
    citations = [citation_from_dict(citation) for citation in citation_dicts]
    result = review_answer_quality(
        question=question, answer=answer, chunks=chunks, citations=citations,
    )

    if result.passed:
        return {
            "external_review_passed": True,
            "external_review_feedback": "",
            "external_review_raw": result.raw_output,
            "node_trace": state.get("node_trace", []) + ["external_reviewer:pass"],
        }

    return {
        "external_review_passed": False,
        "external_review_feedback": result.feedback,
        "external_review_raw": result.raw_output,
        "review_feedback": f"外部审查失败：{result.feedback}",
        "node_trace": state.get("node_trace", []) + ["external_reviewer:fail"],
    }


def route_after_external_review(state: AgentState) -> str:
    """external reviewer 后路由。多个 reviewer 共用 revision_count 作为总修订预算。"""
    if state.get("external_review_passed"):
        return "pass"
    revision_count = int(state.get("revision_count", 0))
    max_revisions = int(state.get("max_revisions", 2))
    if revision_count < max_revisions:
        return "retry"
    return "human_review"


# ---------------------------------------------------------------------------
# Human-in-the-loop
# ---------------------------------------------------------------------------

def build_human_review_payload(state: AgentState) -> dict[str, Any]:
    """构建暂停时展示给人工审核的数据包。"""
    return {
        "needs_human_review": True,
        "answer": state.get("answer", ""),
        "review_feedback": state.get("review_feedback", ""),
        "citation_validation_feedback": state.get("citation_validation_feedback", ""),
        "external_review_feedback": state.get("external_review_feedback", ""),
        "citations": state.get("citations", []),
        "revision_count": int(state.get("revision_count", 0)),
        "max_revisions": int(state.get("max_revisions", 2)),
        "allowed_decisions": ["accept", "revise"],
    }


def normalize_human_review_response(response: Any) -> tuple[Literal["accept", "revise"], str]:
    """校验 Command(resume=...) 传入的人工反馈——外部接口边界必须在进入 State 前校验。"""
    if not isinstance(response, dict):
        raise ValueError("Human review resume value must be a dict.")

    decision = str(response.get("human_decision", "")).strip().lower()
    feedback = str(response.get("human_feedback", "")).strip()
    if decision not in {"accept", "revise"}:
        raise ValueError("human_decision must be 'accept' or 'revise'.")
    if decision == "revise" and not feedback:
        raise ValueError("human_feedback is required when human_decision is 'revise'.")
    return decision, feedback


def human_review_node(state: AgentState) -> dict[str, Any]:
    """人工审核节点：图运行到这里暂停，等待人工 accept/revise。"""
    _track_node(state, "human_review")
    # interrupt() 暂停图执行，外部拿到 payload 展示给人，再用 Command(resume=...) 恢复
    response = interrupt(build_human_review_payload(state))
    decision, feedback = normalize_human_review_response(response)

    if decision == "accept":
        return {
            "human_decision": decision,
            "human_feedback": feedback,
            "needs_human_review": False,
            "node_trace": state.get("node_trace", []) + ["human_review:accept"],
        }

    return {
        "human_decision": decision,
        "human_feedback": feedback,
        "review_feedback": f"人工反馈：{feedback}",
        "needs_human_review": False,
        "node_trace": state.get("node_trace", []) + ["human_review:revise"],
    }


def route_after_human_review(state: AgentState) -> str:
    """人工审核后路由：accept 结束，revise 回 generate。"""
    if state.get("human_decision") == "accept":
        return "accept"
    if state.get("human_decision") == "revise":
        return "revise"
    raise ValueError("human_review_node did not produce a valid human_decision.")


# ---------------------------------------------------------------------------
# 图构建
# ---------------------------------------------------------------------------

def build_graph(checkpointer: Any | None = None):
    """构建完整的 Agent 状态图：retrieve → generate → review → validate → external review。

    条件路由实现了 Loop Engineering 的三层退出保护：
      1. review 通过 → 继续下一个 reviewer
      2. 达到 max_revisions → 转人工
      3. 人工 accept → 结束
    """
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("review", review_node)
    graph.add_node("citation_validator", citation_validator_node)
    graph.add_node("external_reviewer", external_reviewer_node)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "review")

    graph.add_conditional_edges(
        "review", route_after_review,
        {"validate": "citation_validator", "retry": "generate", "human_review": "human_review"},
    )
    graph.add_conditional_edges(
        "citation_validator", route_after_citation_validation,
        {"external_review": "external_reviewer", "retry": "generate", "human_review": "human_review"},
    )
    graph.add_conditional_edges(
        "external_reviewer", route_after_external_review,
        {"pass": END, "retry": "generate", "human_review": "human_review"},
    )
    graph.add_conditional_edges(
        "human_review", route_after_human_review,
        {"accept": END, "revise": "generate"},
    )

    # interrupt/resume 需要 checkpointer；调用方（server.py）传入 SqliteSaver 做跨进程持久化，
    # 这里仍保留 MemorySaver 默认值，方便单测/脚本场景不依赖磁盘文件
    return graph.compile(checkpointer=checkpointer or MemorySaver())


# ---------------------------------------------------------------------------
# 运行接口
# ---------------------------------------------------------------------------

def run_agent(
    question: str,
    persist_dir: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
    max_revisions: int = 2,
    thread_id: str = "default",
    app: Any | None = None,
    mode: str = "qa",
    conversation_history: list[dict[str, str]] | None = None,
    alpha: float = DEFAULT_HYBRID_ALPHA,
    preset_id: str | None = None,
) -> dict[str, Any]:
    """运行 LangGraph RAG Agent，返回最终 State。mode: qa 或 survey。"""
    app = app or build_graph()
    initial_state: AgentState = {
        "question": question,
        "persist_dir": str(persist_dir),
        "model_path": str(model_path),
        "collection_name": collection_name,
        "top_k": top_k,
        "alpha": alpha,
        "revision_count": 0,
        "max_revisions": max_revisions,
        "needs_human_review": False,
        "node_trace": [],
        "mode": mode,
        "preset_id": preset_id or "",
        "conversation_history": conversation_history or [],
        "_thread_id": thread_id,
        "current_node": "",
    }
    try:
        return app.invoke(initial_state, config=build_thread_config(thread_id))
    finally:
        ACTIVE_NODES.pop(thread_id, None)


def build_thread_config(thread_id: str) -> dict[str, Any]:
    """构建 LangGraph 线程配置——thread_id 是 checkpointer 区分暂停任务的 key。"""
    return {"configurable": {"thread_id": thread_id}}


def resume_human_review(
    app: Any,
    thread_id: str,
    human_decision: Literal["accept", "revise"],
    human_feedback: str = "",
) -> dict[str, Any]:
    """恢复暂停在 human_review 的图执行。"""
    resume_value = {
        "human_decision": human_decision,
        "human_feedback": human_feedback,
    }
    try:
        return app.invoke(
            Command(resume=resume_value),
            config=build_thread_config(thread_id),
        )
    finally:
        ACTIVE_NODES.pop(thread_id, None)


def get_interrupt_payload(state: dict[str, Any]) -> dict[str, Any] | None:
    """读取 LangGraph interrupt payload，如果图正处于暂停状态。"""
    interrupts = state.get("__interrupt__")
    if not interrupts:
        return None
    return interrupts[0].value


# ---------------------------------------------------------------------------
# CLI（调试用）
# ---------------------------------------------------------------------------

def print_human_review_request(payload: dict[str, Any]) -> None:
    """打印人工审核请求。"""
    print("Human review required:")
    print(
        f"- revisions={payload.get('revision_count', 0)}/"
        f"{payload.get('max_revisions', 2)}"
    )
    print(f"- review_feedback={payload.get('review_feedback', '')}")
    print("\nCurrent answer:")
    print(payload.get("answer", ""))
    print("\nCitations:")
    for citation in payload.get("citations", []):
        print(
            f"- [{citation['label']}] {citation['source']} "
            f"page={citation['page_number']} chunk={citation['chunk_id']}"
        )


def print_agent_result(state: dict[str, Any]) -> None:
    """打印最终结果或人工审核请求。"""
    payload = get_interrupt_payload(state)
    if payload is not None:
        print_human_review_request(payload)
        return

    print("Node trace:")
    for item in state.get("node_trace", []):
        print(f"- {item}")

    print(f"\nRetrieved chunks: {len(state.get('retrieved_chunks', []))}")
    print(
        "Review: "
        f"passed={state.get('review_passed')} "
        f"revisions={state.get('revision_count', 0)}/{state.get('max_revisions', 2)} "
        f"needs_human_review={state.get('needs_human_review', False)}"
    )
    print(f"Citation validation: passed={state.get('citation_validation_passed')}")
    print(f"External review: passed={state.get('external_review_passed')}")

    if state.get("review_feedback"):
        print(f"Review feedback: {state['review_feedback']}")
    if state.get("citation_validation_feedback"):
        print(f"Citation validation feedback: {state['citation_validation_feedback']}")
    if state.get("external_review_feedback"):
        print(f"External review feedback: {state['external_review_feedback']}")

    print("\nAnswer:")
    print(state.get("answer", ""))
    print("\nCitations:")
    for citation in state.get("citations", []):
        print(
            f"- [{citation['label']}] {citation['source']} "
            f"page={citation['page_number']} chunk={citation['chunk_id']}"
        )
