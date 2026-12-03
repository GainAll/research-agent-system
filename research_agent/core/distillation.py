"""
distillation -- 知识蒸馏：分层摘要体系（C4）

职责：在 chunk（L0）之上构建两层摘要——
  L1 单篇论文摘要：从该论文的 abstract/introduction/conclusion 段落（C3 章节标注
    的副产品）提炼 3-5 句话的核心贡献摘要，写回 manifest.json。
  L2 子领域概要：把若干篇论文的 L1 摘要合并，生成一段"这个方向在做什么"的
    概述，按调用方指定的分组（如 category=classic/trending/latest）写入
    papers/cluster_summaries.json。
  L3 领域综述已经由现有的 /runs survey 模式按需生成（基于全量 chunk 检索 +
    LLM 综合），不需要额外预计算和存储——分层摘要体系到 L2 即可，L3 是
    "现场生成"而不是"预先沉淀"的一层。
设计意图：
  L1 不读全文，只读 abstract+introduction+conclusion（C3 的章节标注让这个
  筛选变得可能），既控制成本（不需要把几十页论文全喂给 LLM），又抓住了
  论文核心贡献描述本来就集中在这三个章节的特点；没有章节标注信息（非 PDF
  来源、或解析失败退回纯文本）时退回前几个 chunk，保证总能生成点什么。
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb

from research_agent.core.ingest import DEFAULT_COLLECTION_NAME
from research_agent.core.llm_client import generate_chat_completion

DEFAULT_PAPERS_DIR = Path("papers")
DEFAULT_MANIFEST_PATH = DEFAULT_PAPERS_DIR / "manifest.json"
DEFAULT_CLUSTER_SUMMARY_PATH = DEFAULT_PAPERS_DIR / "cluster_summaries.json"

_L1_SECTIONS = {"abstract", "introduction", "conclusion"}
_L1_CHAR_BUDGET = 6000  # 控制喂给 LLM 的字符数，避免长论文摘要调用成本失控


# ---------------------------------------------------------------------------
# 本地 JSON 存储（复用 manifest.json 的"轻量元数据落盘"惯例）
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict:
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def save_manifest(manifest: dict, manifest_path: Path = DEFAULT_MANIFEST_PATH) -> None:
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def load_cluster_summaries(path: Path = DEFAULT_CLUSTER_SUMMARY_PATH) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_cluster_summaries(data: dict, path: Path = DEFAULT_CLUSTER_SUMMARY_PATH) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# L1：单篇论文摘要
# ---------------------------------------------------------------------------

def select_summary_source_text(chunks_with_metadata: list[dict]) -> str:
    """从 chunk 列表里挑 abstract/introduction/conclusion 段落作为摘要原料；
    没有章节标注信息时退回前几个 chunk（按页码排过序）。"""
    prioritized = [c for c in chunks_with_metadata if c.get("section") in _L1_SECTIONS]
    pool = prioritized or chunks_with_metadata[:6]

    parts: list[str] = []
    total = 0
    for item in pool:
        text = item.get("text", "")
        if total + len(text) > _L1_CHAR_BUDGET:
            break
        parts.append(text)
        total += len(text)
    return "\n\n".join(parts)


def summarize_paper(source_text: str, title: str = "") -> str:
    """L1：基于 abstract/introduction/conclusion 文本生成单篇论文摘要。"""
    if not source_text.strip():
        return ""

    prompt = (
        f"论文标题：{title}\n\n"
        f"以下是这篇论文的摘要/引言/结论片段：\n{source_text}\n\n"
        "请用 3-5 句话总结这篇论文的核心贡献：解决了什么问题，用了什么方法，"
        "效果如何。只输出摘要正文，不要标题或多余说明。"
    )
    return generate_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    ).strip()


def generate_paper_summary(
    source: str,
    persist_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> str:
    """拉取某篇论文在 ChromaDB 里的全部 chunk，生成并落盘 L1 摘要。"""
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_collection(collection_name)
    result = collection.get(where={"source": source}, include=["documents", "metadatas"])

    items = [
        {
            "text": doc,
            "section": meta.get("section", "unknown"),
            "page_number": meta.get("page_number", 0),
        }
        for doc, meta in zip(result["documents"], result["metadatas"])
    ]
    items.sort(key=lambda x: x["page_number"])  # 按页码排序，保证 abstract 排在前面

    source_text = select_summary_source_text(items)

    manifest = load_manifest(manifest_path)
    title = manifest.get(source, {}).get("title", source)
    summary = summarize_paper(source_text, title=title)

    manifest.setdefault(source, {})["summary"] = summary
    save_manifest(manifest, manifest_path)
    return summary


# ---------------------------------------------------------------------------
# L2：子领域概要
# ---------------------------------------------------------------------------

def summarize_cluster(paper_summaries: list[tuple[str, str]], cluster_label: str) -> str:
    """L2：把同一分组下若干篇论文的 L1 摘要合并成概述。"""
    if not paper_summaries:
        return ""

    listing = "\n".join(f"- {title}：{summary}" for title, summary in paper_summaries)
    prompt = (
        f"以下是「{cluster_label}」分组下若干篇论文的摘要：\n{listing}\n\n"
        "请综合这些摘要，用一段话（5-8 句）概述这个分组整体在做什么方向的研究、"
        "主要的方法路线有哪些、彼此之间的共性或差异。只输出概述正文。"
    )
    return generate_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    ).strip()


def generate_cluster_summary(
    sources: list[str],
    cluster_label: str,
    persist_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    cluster_summary_path: Path = DEFAULT_CLUSTER_SUMMARY_PATH,
) -> str:
    """汇总一组论文的 L1 摘要（缺失则现场生成），产出 L2 概述并落盘。"""
    manifest = load_manifest(manifest_path)
    paper_summaries: list[tuple[str, str]] = []

    for source in sources:
        entry = manifest.get(source, {})
        summary = entry.get("summary")
        if not summary:
            summary = generate_paper_summary(source, persist_dir, collection_name, manifest_path)
            manifest = load_manifest(manifest_path)  # 重新读一次，拿到刚写回的内容
        title = manifest.get(source, {}).get("title", source)
        paper_summaries.append((title, summary))

    overview = summarize_cluster(paper_summaries, cluster_label)

    clusters = load_cluster_summaries(cluster_summary_path)
    clusters[cluster_label] = {"summary": overview, "sources": sources}
    save_cluster_summaries(clusters, cluster_summary_path)
    return overview


# ---------------------------------------------------------------------------
# E2：综述生成消费分层摘要——把 L1/L2 蒸馏结果喂给 survey 模式
# ---------------------------------------------------------------------------

def get_relevant_summaries(
    sources: set[str],
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    cluster_summary_path: Path = DEFAULT_CLUSTER_SUMMARY_PATH,
) -> str:
    """给定本次检索命中的论文文件名集合，拼出"已蒸馏知识"文本块。

    L1：命中论文里已经生成过摘要的，直接给一句话概述（没生成过的跳过，
        不在 survey 请求路径上现场生成，避免拖慢响应）。
    L2：sources 与某个 cluster 的成员有交集，就把该 cluster 的整体概述也带上——
        即使这次检索只命中了 cluster 里的一两篇论文，模型也能看到"这个方向整体在做什么"。
    """
    manifest = load_manifest(manifest_path)
    l1_lines = [
        f"- {manifest.get(source, {}).get('title', source)}：{manifest[source]['summary']}"
        for source in sources
        if manifest.get(source, {}).get("summary")
    ]

    clusters = load_cluster_summaries(cluster_summary_path)
    l2_lines = [
        f"- 「{label}」：{info['summary']}"
        for label, info in clusters.items()
        if sources & set(info.get("sources", []))
    ]

    parts: list[str] = []
    if l2_lines:
        parts.append("子领域概要（L2）：\n" + "\n".join(l2_lines))
    if l1_lines:
        parts.append("相关论文摘要（L1）：\n" + "\n".join(l1_lines))
    return "\n\n".join(parts)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate hierarchical (L1/L2) summaries for the knowledge base.")
    sub = parser.add_subparsers(dest="command", required=True)

    paper_parser = sub.add_parser("paper", help="Generate L1 summary for one paper.")
    paper_parser.add_argument("source", help="Filename as stored in manifest/chroma 'source' field")
    paper_parser.add_argument("--persist-dir", type=Path, default=Path(".chroma"))
    paper_parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)

    cluster_parser = sub.add_parser("cluster", help="Generate L2 cluster summary from multiple papers.")
    cluster_parser.add_argument("--sources", nargs="+", required=True)
    cluster_parser.add_argument("--label", required=True)
    cluster_parser.add_argument("--persist-dir", type=Path, default=Path(".chroma"))
    cluster_parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)

    args = parser.parse_args()

    if args.command == "paper":
        print(generate_paper_summary(args.source, persist_dir=args.persist_dir, collection_name=args.collection_name))
    elif args.command == "cluster":
        print(
            generate_cluster_summary(
                args.sources,
                cluster_label=args.label,
                persist_dir=args.persist_dir,
                collection_name=args.collection_name,
            )
        )
