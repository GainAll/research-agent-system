"""
ingest -- PDF 解析 + embedding + ChromaDB 入库

职责：RAG 数据摄入全链路——从 PDF 文件到可检索的向量库。
设计意图：
  整个 RAG 流水线的起点。PDF → 文本页 → 文本块 → embedding → ChromaDB。
  chunk_size=900 是因为中文论文一页约 800-1200 字，900 保证大多数段落不会被截断。
  embedding 和 PDF 解析都在本地完成，只有答案生成才调外部 API——数据安全边界。

学习要点：
  - RecursiveCharacterTextSplitter 的 separators 优先级决定了切分质量
  - normalize_embeddings=True 配合 cosine 距离才有意义
  - upsert 保证同一篇 PDF 重复入库时幂等
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import fitz  # PyMuPDF：PDF 文本提取
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_PREVIEW_COUNT = 3
DEFAULT_MODEL_PATH = Path("models/bge-m3")
DEFAULT_COLLECTION_NAME = "research_chunks"
DEFAULT_BATCH_SIZE = 16
EXPECTED_EMBEDDING_DIM = 1024
CHROMA_DISTANCE_METADATA = {"hnsw:space": "cosine"}


@dataclass(frozen=True)
class PageText:
    """从 PDF 单页提取的文本（不可变）。"""
    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    """文本块及其用于检索和引用的元数据（不可变）。"""
    chunk_id: str
    source: str
    page_number: int
    text: str
    section: str = "unknown"  # C3 元数据丰富化：所属论文章节（intro/method/exp/conclusion 等）


def extract_pages(pdf_path: Path) -> list[PageText]:
    """读取 PDF 文件，按页提取非空文本（PyMuPDF 纯文本，Docling 不可用时的 fallback）。"""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path}")

    pages: list[PageText] = []
    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            text = page.get_text("text").strip()
            if text:
                pages.append(PageText(page_number=page_index + 1, text=text))
    return pages


def extract_pages_with_docling(pdf_path: Path) -> list[PageText]:
    """用 Docling 按页导出 Markdown（保留表格/公式结构），仍按页码切分以保留引用定位能力。

    Docling 解析整篇 PDF 一次性完成，按页导出只是重新切片同一份解析结果，
    所以这里没有重复跑版式分析——cost 只在 convert() 那一次。
    """
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    document = result.document

    pages: list[PageText] = []
    for page_no in sorted(document.pages.keys()):
        text = document.export_to_markdown(page_no=page_no).strip()
        if text:
            pages.append(PageText(page_number=page_no, text=text))
    return pages


# C3 元数据丰富化：章节标题的正则模式（按出现顺序检测，标题行通常很短，
# 兼容 Markdown 的 "## Introduction" 和纯文本的 "1. Introduction" / "I. INTRODUCTION"）
_SECTION_HEADING_PATTERNS: list[tuple[str, "re.Pattern[str]"]] = [
    ("abstract", re.compile(r"^#{0,4}\s*\**\s*(\d+\.?|[ivx]+\.?)?\s*abstract\b", re.IGNORECASE)),
    ("introduction", re.compile(r"^#{0,4}\s*\**\s*(\d+\.?|[ivx]+\.?)?\s*introduction\b", re.IGNORECASE)),
    ("related_work", re.compile(r"^#{0,4}\s*\**\s*(\d+\.?|[ivx]+\.?)?\s*related\s*work", re.IGNORECASE)),
    ("background", re.compile(r"^#{0,4}\s*\**\s*(\d+\.?|[ivx]+\.?)?\s*background\b", re.IGNORECASE)),
    ("method", re.compile(
        r"^#{0,4}\s*\**\s*(\d+\.?|[ivx]+\.?)?\s*(method(ology)?|approach|model architecture)\b",
        re.IGNORECASE,
    )),
    ("experiment", re.compile(
        r"^#{0,4}\s*\**\s*(\d+\.?|[ivx]+\.?)?\s*(experiment|evaluation|results?)\b",
        re.IGNORECASE,
    )),
    ("discussion", re.compile(r"^#{0,4}\s*\**\s*(\d+\.?|[ivx]+\.?)?\s*discussion\b", re.IGNORECASE)),
    ("conclusion", re.compile(r"^#{0,4}\s*\**\s*(\d+\.?|[ivx]+\.?)?\s*conclusions?\b", re.IGNORECASE)),
    ("references", re.compile(r"^#{0,4}\s*\**\s*(references|acknowledg(e|ments?))", re.IGNORECASE)),
]
_MAX_HEADING_LINE_LENGTH = 60


def _detect_section(text: str) -> str | None:
    """逐行扫描文本，返回第一个匹配到的章节标题。

    取第一个而不是最后一个：一个 chunk 如果跨了两个章节（短章节被夹在中间），
    chunk 开头/前段的标题代表它主要归属的章节，靠后才出现的新标题往往只占
    chunk 末尾一点篇幅，真正属于那个新章节的内容会在下一个 chunk 里。
    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) > _MAX_HEADING_LINE_LENGTH:
            continue
        for section_name, pattern in _SECTION_HEADING_PATTERNS:
            if pattern.match(stripped):
                return section_name
    return None


def split_pages(
    pages: list[PageText],
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """将页面文本切分成块，保留来源、页码元数据，并按检测到的标题标注所属章节。"""
    # separators 按优先级排列：换段 → 换行 → 中文句号 → 英文句号 → 空格 → 单字
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )

    chunks: list[TextChunk] = []
    current_section = "unknown"
    for page in pages:
        page_chunks = splitter.split_text(page.text)
        for chunk_index, chunk_text in enumerate(page_chunks, start=1):
            # 章节标题可能出现在 chunk 内部（而不只是开头），检测到就更新"当前章节"，
            # 没检测到则沿用上一个 chunk 的章节——章节是跨多个 chunk 持续的状态
            detected = _detect_section(chunk_text)
            if detected:
                current_section = detected
            chunks.append(
                TextChunk(
                    chunk_id=f"p{page.page_number}-c{chunk_index}",
                    source=source,
                    page_number=page.page_number,
                    text=chunk_text,
                    section=current_section,
                )
            )
    return chunks


def build_chunks(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[PageText], list[TextChunk]]:
    """完整摄入流水线：PDF → 页面 → 文本块。

    Docling 是主路径（表格/公式/多栏排版解析质量更高，且仍按页导出，
    不丢失页码用于引用定位）；解析失败（依赖缺失、文档损坏等）时
    fallback 到 PyMuPDF 纯文本提取，保证旧链路始终可用。
    """
    try:
        pages = extract_pages_with_docling(pdf_path)
        if not pages:
            raise ValueError("Docling returned no extractable text.")
    except Exception as exc:
        print(f"[ingest] Docling failed for {pdf_path.name}, falling back to PyMuPDF: {exc}", file=sys.stderr)
        pages = extract_pages(pdf_path)

    chunks = split_pages(
        pages=pages,
        source=pdf_path.name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return pages, chunks


def build_chunks_from_markdown(
    markdown_text: str,
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """从已经解析好的 Markdown 文本直接切块（非 PDF 文件 / URL 抓取内容走这条路径）。

    这类来源没有天然的"页"概念（DOCX/网页正文等），page_number 统一记 1，
    citation 元数据里仍保留 source 文件名/URL 做溯源。
    """
    pages = [PageText(page_number=1, text=markdown_text)]
    return split_pages(
        pages=pages,
        source=source,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def preview_chunks(chunks: list[TextChunk], preview_count: int) -> None:
    """打印前 N 个块的简短预览。"""
    for chunk in chunks[:preview_count]:
        preview = " ".join(chunk.text.split())
        if len(preview) > 180:
            preview = f"{preview[:180]}..."
        print(
            f"- {chunk.chunk_id} | page {chunk.page_number} | "
            f"{len(chunk.text)} chars | {preview}"
        )


def load_embedding_model(model_path: Path) -> SentenceTransformer:
    """加载本地 BGE-M3 embedding 模型。"""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Embedding model directory does not exist: {model_path}\n"
            "Run `python scripts/download_model.py` first."
        )
    return SentenceTransformer(str(model_path))


def validate_embedding_dimension(embedding: list[float]) -> None:
    """确认 embedding 维度符合 BGE-M3 预期（1024 维）。"""
    actual_dim = len(embedding)
    if actual_dim != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            "Unexpected embedding dimension: "
            f"expected {EXPECTED_EMBEDDING_DIM}, got {actual_dim}. "
            "The ChromaDB collection should not be reused with this model."
        )


def embed_chunks(
    chunks: list[TextChunk],
    model: SentenceTransformer,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """将文本块批量转换成 1024 维 embedding 向量。"""
    if not chunks:
        return []

    # normalize_embeddings=True 让向量长度为 1，配合 cosine 距离更稳定
    embeddings = model.encode(
        [chunk.text for chunk in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).tolist()

    validate_embedding_dimension(embeddings[0])
    return embeddings


def get_chroma_collection(
    persist_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """创建或读取 ChromaDB collection，强制校验 cosine 距离设置。"""
    client = chromadb.PersistentClient(path=str(persist_dir))

    # get_or_create_collection 已有时不会用新 metadata 覆盖，所以必须读回校验
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata=CHROMA_DISTANCE_METADATA,
    )

    distance_metric = (collection.metadata or {}).get("hnsw:space")
    if distance_metric != "cosine":
        raise ValueError(
            f"Collection `{collection_name}` uses `{distance_metric}` distance, "
            "but this project requires `cosine`. Use a new persist directory or "
            "delete the old collection before ingesting."
        )
    return collection


DEFAULT_DEDUP_SIMILARITY_THRESHOLD = 0.95


def deduplicate_against_collection(
    chunks: list[TextChunk],
    embeddings: list[list[float]],
    persist_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    similarity_threshold: float = DEFAULT_DEDUP_SIMILARITY_THRESHOLD,
) -> tuple[list[TextChunk], list[list[float]]]:
    """C1 语义去重：过滤掉与 collection 中已有 chunk 高度相似的新 chunk。

    在 write_chunks_to_chroma 之前调用——避免同一篇论文被不同来源重复下载、
    或不同论文之间有大段重叠内容（如同系列工作复用的相关工作综述段落）时，
    把近乎相同的文本块反复存进向量库。collection 为空（首次入库）时直接跳过，
    省一次没有意义的查询。
    """
    if not chunks:
        return chunks, embeddings

    collection = get_chroma_collection(persist_dir=persist_dir, collection_name=collection_name)
    if collection.count() == 0:
        return chunks, embeddings

    results = collection.query(query_embeddings=embeddings, n_results=1, include=["distances"])

    kept_chunks: list[TextChunk] = []
    kept_embeddings: list[list[float]] = []
    skipped = 0
    for chunk, embedding, distances in zip(chunks, embeddings, results["distances"]):
        # cosine 距离 = 1 - cosine 相似度（collection 强制要求 hnsw:space=cosine）
        similarity = (1 - distances[0]) if distances else 0.0
        if similarity >= similarity_threshold:
            skipped += 1
            continue
        kept_chunks.append(chunk)
        kept_embeddings.append(embedding)

    if skipped:
        print(
            f"[ingest] Semantic dedup: skipped {skipped}/{len(chunks)} near-duplicate chunks "
            f"(similarity >= {similarity_threshold}) in {collection_name}",
            file=sys.stderr,
        )

    return kept_chunks, kept_embeddings


DEFAULT_DENSITY_BATCH_SIZE = 10
DEFAULT_DENSITY_SCORE = 3  # LLM 打分失败时的中性默认分，不阻塞入库流程
_DENSITY_PROMPT_CHARS = 500  # 每个 chunk 截断长度——打分只需要看个大概，不需要全文


def score_chunk_density_batch(
    chunks: list[TextChunk],
    batch_size: int = DEFAULT_DENSITY_BATCH_SIZE,
) -> list[int]:
    """C2 信息密度评分：用 LLM 批量给 chunk 打 1-5 分，避免逐条调用太贵。

    评分维度：这段文本对"理解论文核心贡献"有多大信息量——核心方法/关键实验数据/
    重要论点给高分，页眉页脚/参考文献列表/重复模板句给低分。批量打分（默认每批 10
    条）是为了控制 LLM 调用次数；只在新入库的 chunk 上跑，不回头给已有数据重新打分
    （否则几千个 chunk 的存量库会产生大量不必要的 API 调用）。
    """
    from research_agent.core.llm_client import generate_chat_completion

    if not chunks:
        return []

    scores: list[int] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        numbered_texts = "\n\n".join(
            f"[{i}] {chunk.text[:_DENSITY_PROMPT_CHARS]}" for i, chunk in enumerate(batch)
        )
        prompt = (
            "你是论文质量评估助手。给下面编号的文本块逐个打 1-5 分的信息密度分：\n"
            "5分=核心方法/关键实验数据/重要论点；3分=背景介绍/一般性描述；\n"
            "1分=页眉页脚/参考文献列表/重复模板句/几乎没有信息量的片段。\n"
            "只返回 JSON 数组，长度和文本块数量一致，不要任何额外说明。例如：[5,3,1,4]\n\n"
            f"{numbered_texts}"
        )
        try:
            response = generate_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            scores.extend(_parse_density_scores(response, expected_len=len(batch)))
        except Exception as exc:
            print(f"[ingest] Density scoring failed for batch at offset {start}: {exc}", file=sys.stderr)
            scores.extend([DEFAULT_DENSITY_SCORE] * len(batch))

    return scores


def _parse_density_scores(response: str, expected_len: int) -> list[int]:
    """解析 LLM 返回的 JSON 分数数组；长度或格式不对时整批退回中性默认分。"""
    import json

    text = response.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[len("json"):]

    try:
        raw_scores = json.loads(text.strip())
        if not isinstance(raw_scores, list) or len(raw_scores) != expected_len:
            raise ValueError("Score array missing or length mismatch")
        return [max(1, min(5, int(s))) for s in raw_scores]
    except Exception:
        return [DEFAULT_DENSITY_SCORE] * expected_len


def write_chunks_to_chroma(
    chunks: list[TextChunk],
    embeddings: list[list[float]],
    persist_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    extra_metadata: dict[str, Any] | None = None,
    per_chunk_metadata: list[dict[str, Any]] | None = None,
) -> int:
    """把文本、向量和元数据写入本地 ChromaDB。

    extra_metadata: 额外的 metadata 字段（如 arxiv_url），统一合并到每个 chunk。
    per_chunk_metadata: 和 chunks 一一对应的逐条 metadata（如 C2 的 density_score），
      用于"同一批里每条 chunk 取值不同"的场景，extra_metadata 做不到这点。
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk count ({len(chunks)}) and embedding count ({len(embeddings)}) "
            "must match."
        )
    if per_chunk_metadata is not None and len(per_chunk_metadata) != len(chunks):
        raise ValueError(
            f"per_chunk_metadata length ({len(per_chunk_metadata)}) must match "
            f"chunk count ({len(chunks)})."
        )

    collection = get_chroma_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    # upsert：同一文件同一页同一块重复入库时幂等覆盖
    ids = [f"{chunk.source}:{chunk.chunk_id}" for chunk in chunks]
    metadatas = [
        {
            "source": chunk.source,
            "page_number": chunk.page_number,
            "chunk_id": chunk.chunk_id,
            "section": chunk.section,
            **(extra_metadata or {}),
            **(per_chunk_metadata[i] if per_chunk_metadata else {}),
        }
        for i, chunk in enumerate(chunks)
    ]
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=[chunk.text for chunk in chunks],
        metadatas=metadatas,
    )
    return len(chunks)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="解析 PDF 并预览用于 RAG 流水线的文本块。"
    )
    parser.add_argument("pdf_path", type=Path, help="PDF 文件的路径")
    parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
        help=f"每个块的最大字符数。默认: {DEFAULT_CHUNK_SIZE}",
    )
    parser.add_argument(
        "--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
        help=f"相邻块重叠字符数。默认: {DEFAULT_CHUNK_OVERLAP}",
    )
    parser.add_argument(
        "--preview-count", type=int, default=DEFAULT_PREVIEW_COUNT,
        help=f"预览块数量。默认: {DEFAULT_PREVIEW_COUNT}",
    )
    parser.add_argument(
        "--persist-dir", type=Path, default=None,
        help="ChromaDB 持久化目录；不传则只预览。",
    )
    parser.add_argument(
        "--model-path", type=Path, default=DEFAULT_MODEL_PATH,
        help=f"BGE-M3 本地模型目录。默认: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--collection-name", default=DEFAULT_COLLECTION_NAME,
        help=f"ChromaDB collection 名称。默认: {DEFAULT_COLLECTION_NAME}",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"embedding 批处理大小。默认: {DEFAULT_BATCH_SIZE}",
    )
    return parser.parse_args()


def main() -> None:
    """从命令行运行 PDF 解析和入库流程。"""
    args = parse_args()
    pages, chunks = build_chunks(
        pdf_path=args.pdf_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print(f"PDF: {args.pdf_path}")
    print(f"Pages with extractable text: {len(pages)}")
    print(f"Chunks: {len(chunks)}")

    if not chunks:
        print("No text chunks were created. The PDF may be scanned or image-only.")
        return

    print(f"Previewing first {min(args.preview_count, len(chunks))} chunks:")
    preview_chunks(chunks, preview_count=args.preview_count)

    if args.persist_dir is None:
        return

    print("Loading embedding model...")
    model = load_embedding_model(args.model_path)

    print("Embedding chunks...")
    embeddings = embed_chunks(chunks=chunks, model=model, batch_size=args.batch_size)

    print("Writing chunks to ChromaDB...")
    written_count = write_chunks_to_chroma(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
    )
    print(f"Stored {written_count} chunks to {args.persist_dir}/{args.collection_name}")


if __name__ == "__main__":
    main()
