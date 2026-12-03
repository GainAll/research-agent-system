"""
answer -- 带引用的 RAG 答案生成

职责：编排检索 + LLM 生成，输出带引用标签的结构化答案。
设计意图：
  answer 层只编排已有能力——检索来自 query.py，模型调用来自 llm_client.py。
  Citation 引用集合在 prompt 构建前确定，保证生成节点和最终输出的引用编号一致。
  没有检索到证据时不调 LLM，防止模型凭常识回答、破坏 RAG 可追溯性。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from .ingest import DEFAULT_COLLECTION_NAME, DEFAULT_MODEL_PATH
from .llm_client import generate_chat_completion
from .query import DEFAULT_TOP_K, RetrievedChunk, search_chunks


@dataclass(frozen=True)
class Citation:
    """允许 LLM 引用的来源；回答只能引用这里出现过的 label。"""
    label: str
    source: str
    page_number: int
    chunk_id: str


@dataclass(frozen=True)
class GeneratedAnswer:
    """RAG 输出接口：回答文本 + 本次允许引用的证据集合。"""
    answer: str
    citations: list[Citation]


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """为检索到的文本块创建稳定的引用标签 S1/S2/...。"""
    return [
        Citation(
            label=f"S{index}",
            source=chunk.source,
            page_number=chunk.page_number,
            chunk_id=chunk.chunk_id,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]


def build_context(chunks: list[RetrievedChunk], citations: list[Citation]) -> str:
    """把检索到的文本块格式化成给模型使用的紧凑 context。"""
    context_parts: list[str] = []
    for chunk, citation in zip(chunks, citations):
        context_parts.append(
            "\n".join(
                [
                    f"[{citation.label}]",
                    f"source: {citation.source}",
                    f"page: {citation.page_number}",
                    f"chunk_id: {citation.chunk_id}",
                    f"text: {chunk.text}",
                ]
            )
        )
    return "\n\n".join(context_parts)


def build_messages(
    question: str,
    context: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """构建 RAG 答案生成的 prompt 消息。

    history（D2 多轮对话记忆）是同一个 conversation 里之前几轮的 {question, answer}，
    按 user/assistant 顺序插在 system 之后、本轮问题之前——让模型知道"你刚才问过什么、
    我答过什么"，能处理"那它呢"这类指代上文的追问。history 里的回答不重新验证引用，
    只是对话上下文，本轮的引用仍然只能来自本轮的 context。
    """
    system_prompt = (
        "You are a research assistant. Answer only with evidence from the "
        "provided context. If the context is insufficient, say so clearly. "
        "When using evidence, cite it with labels like [S1] or [S2]. Do not "
        "invent citations, page numbers, or sources."
    )
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Context:\n{context}\n\n"
        "Write a concise answer in Chinese. Include citations inline."
    )

    messages = [{"role": "system", "content": system_prompt}]
    for turn in history or []:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def generate_answer(
    question: str,
    persist_dir: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
) -> GeneratedAnswer:
    """检索证据并生成带引用的答案。"""
    chunks = search_chunks(
        question=question,
        persist_dir=persist_dir,
        model_path=model_path,
        collection_name=collection_name,
        top_k=top_k,
    )
    if not chunks:
        raise ValueError("No chunks were retrieved. Ingest documents first.")

    citations = build_citations(chunks)
    context = build_context(chunks=chunks, citations=citations)
    messages = build_messages(question=question, context=context)
    answer = generate_chat_completion(messages=messages)
    return GeneratedAnswer(answer=answer, citations=citations)


def print_answer(result: GeneratedAnswer) -> None:
    """打印答案和引用集合。"""
    print("Answer:")
    print(result.answer)
    print("\nCitations:")
    for citation in result.citations:
        print(
            f"- [{citation.label}] {citation.source} "
            f"page={citation.page_number} chunk={citation.chunk_id}"
        )


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="使用 ChromaDB 文本块生成带引用的回答。"
    )
    parser.add_argument("question", help="用户问题。")
    parser.add_argument(
        "--persist-dir", type=Path, default=Path(".chroma"),
        help="ChromaDB 持久化目录。默认: .chroma",
    )
    parser.add_argument(
        "--model-path", type=Path, default=DEFAULT_MODEL_PATH,
        help=f"BGE-M3 模型目录。默认: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--collection-name", default=DEFAULT_COLLECTION_NAME,
        help=f"ChromaDB collection 名称。默认: {DEFAULT_COLLECTION_NAME}",
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help=f"检索文本块数量。默认: {DEFAULT_TOP_K}",
    )
    return parser.parse_args()


def main() -> None:
    """从命令行运行 RAG 答案生成。"""
    args = parse_args()
    result = generate_answer(
        question=args.question,
        persist_dir=args.persist_dir,
        model_path=args.model_path,
        collection_name=args.collection_name,
        top_k=args.top_k,
    )
    print_answer(result)


if __name__ == "__main__":
    main()
