"""
query -- 向量检索层

职责：将用户问题向量化，从 ChromaDB 检索最相关的文本块。
设计意图：
  查询层只读取已有向量库，不负责写入。
  必须和入库阶段使用同一个 BGE-M3 模型，否则两边不在同一个向量空间。
  用 query_embeddings 而非 query_texts，避免触发 ChromaDB 默认 embedding 模型。

学习要点：
  - cosine 相似度只比较方向不比较幅度，归一化后的 embedding 更适合语义检索
  - ChromaDB query 返回值外层是批量结构，单问题取 [0]
"""

from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from .ingest import (
    CHROMA_DISTANCE_METADATA,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MODEL_PATH,
    load_embedding_model,
    validate_embedding_dimension,
)


DEFAULT_TOP_K = 5
DEFAULT_HYBRID_ALPHA = 0.5  # 向量检索在融合排序里的权重占比，(1-alpha) 是 BM25 的权重
_RRF_K = 60  # Reciprocal Rank Fusion 的平滑常数，业界惯用值（如 Elasticsearch 的 RRF 实现）

# (persist_dir, collection_name) -> (chunk_count, fingerprint, BM25Okapi, doc_ids, metadatas, documents)
# 用 chunk_count + fingerprint 判断知识库是否变化过——比每次都重新分词全量语料
# 建索引划算，又不需要引入文件监听之类的复杂缓存失效机制
_BM25_CACHE: dict[tuple[str, str], tuple[int, str, Any, list[str], list[dict], list[str]]] = {}


@dataclass(frozen=True)
class RetrievedChunk:
    """向量检索返回的文本块，携带元数据供后续生成和引用溯源使用。"""
    text: str
    source: str
    page_number: int
    chunk_id: str
    distance: float


def embed_question(question: str, model_path: Path = DEFAULT_MODEL_PATH) -> list[float]:
    """把用户问题转换成与文档 chunk 相同的 embedding 向量空间。"""
    model = load_embedding_model(model_path)
    embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0].tolist()
    validate_embedding_dimension(embedding)
    return embedding


def get_existing_collection(
    persist_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """读取已存在的 ChromaDB collection，校验距离度量设置。"""
    client = chromadb.PersistentClient(path=str(persist_dir))
    # 故意不用 get_or_create_collection，避免查询时悄悄创建空知识库
    collection = client.get_collection(name=collection_name)

    distance_metric = (collection.metadata or {}).get("hnsw:space")
    expected_metric = CHROMA_DISTANCE_METADATA["hnsw:space"]
    if distance_metric != expected_metric:
        raise ValueError(
            f"Collection `{collection_name}` uses `{distance_metric}` distance, "
            f"but retrieval expects `{expected_metric}`."
        )

    if collection.count() == 0:
        raise ValueError(
            f"Collection `{collection_name}` is empty. Run ingest first."
        )
    return collection


def search_chunks(
    question: str,
    persist_dir: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievedChunk]:
    """将问题向量化，从 ChromaDB 检索最相似的 top_k 个文本块。"""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_embedding = embed_question(question=question, model_path=model_path)
    collection = get_existing_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )

    # 用 query_embeddings 而非 query_texts——避免触发 ChromaDB 默认 embedding 模型
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    return [
        RetrievedChunk(
            text=document,
            source=str(metadata["source"]),
            page_number=int(metadata["page_number"]),
            chunk_id=str(metadata["chunk_id"]),
            distance=float(distance),
        )
        for document, metadata, distance in zip(documents, metadatas, distances)
    ]


def _tokenize(text: str) -> list[str]:
    """混合分词：jieba 切中文词 + regex 切英文数字——纯 regex 会把中文整段丢掉，
    BM25 在中文为主的知识库（综述生成、Skill 摘要等中文产出场景）上完全失效。
    jieba 切出来的英文/数字 token 仍按原来的 regex 规则归一化（小写），保证
    中英混排文本里同一个英文词不会因为大小写或标点被切成两种不同 token。
    """
    import jieba

    tokens: list[str] = []
    for word in jieba.cut(text):
        word = word.strip()
        if not word:
            continue
        if re.search(r"[一-鿿]", word):
            tokens.append(word)
        else:
            tokens.extend(re.findall(r"[a-z0-9]+", word.lower()))
    return tokens


def _cache_fingerprint(collection: Any) -> str:
    """用前 10 个 ID 的哈希做指纹——只比 chunk_count 更可靠地检测内容变化：
    "删掉 N 条、又新增 N 条"这种总数不变但内容已经换了的情况，count 发现不了，
    指纹能发现（删除/新增改变了 collection 内部存储顺序里靠前的那批 ID）。
    只取前 10 个、不取 documents/metadatas，是为了让这次校验本身足够便宜，
    不会比直接重建索引还慢。"""
    sample_ids = collection.get(limit=10, include=[])["ids"]
    return hashlib.md5("".join(sorted(sample_ids)).encode()).hexdigest()[:8]


def _get_bm25_index(
    persist_dir: Path, collection_name: str
) -> tuple[Any, list[str], list[dict], list[str]]:
    """构建/复用 BM25 索引。count + 指纹都没变就直接用缓存，避免每次查询都重新分词全量语料。"""
    from rank_bm25 import BM25Okapi

    collection = get_existing_collection(persist_dir=persist_dir, collection_name=collection_name)
    cache_key = (str(persist_dir), collection_name)
    current_count = collection.count()
    current_fingerprint = _cache_fingerprint(collection)

    cached = _BM25_CACHE.get(cache_key)
    if cached and cached[0] == current_count and cached[1] == current_fingerprint:
        return cached[2], cached[3], cached[4], cached[5]

    all_data = collection.get(include=["documents", "metadatas"])
    doc_ids, documents, metadatas = all_data["ids"], all_data["documents"], all_data["metadatas"]
    bm25 = BM25Okapi([_tokenize(doc) for doc in documents])

    _BM25_CACHE[cache_key] = (current_count, current_fingerprint, bm25, doc_ids, metadatas, documents)
    return bm25, doc_ids, metadatas, documents


def hybrid_search(
    question: str,
    persist_dir: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
    alpha: float = DEFAULT_HYBRID_ALPHA,
) -> list[RetrievedChunk]:
    """向量检索 + BM25 关键词检索，用 RRF（按排名而不是原始分数）融合排序。

    向量检索擅长语义相似但抓不住精确术语（模型简称、缩写），BM25 擅长精确关键词
    匹配但不懂语义改写——两者分数量纲完全不同，直接相加无意义，所以按各自排名的
    倒数融合（RRF），alpha 控制两路排名各自的权重占比。
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    collection = get_existing_collection(persist_dir=persist_dir, collection_name=collection_name)
    # 每路多取几倍候选再融合截断——避免"两路都排名靠后但融合后应该靠前"的结果被漏掉
    candidate_k = min(top_k * 4, collection.count())

    query_embedding = embed_question(question=question, model_path=model_path)
    vector_result = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )
    vector_ids = vector_result["ids"][0]
    vector_rank = {doc_id: rank for rank, doc_id in enumerate(vector_ids)}
    vector_lookup = {
        doc_id: (doc, meta, dist)
        for doc_id, doc, meta, dist in zip(
            vector_ids, vector_result["documents"][0], vector_result["metadatas"][0],
            vector_result["distances"][0],
        )
    }

    bm25, doc_ids, metadatas, documents = _get_bm25_index(persist_dir, collection_name)
    bm25_scores = bm25.get_scores(_tokenize(question))
    bm25_top_indices = sorted(range(len(doc_ids)), key=lambda i: bm25_scores[i], reverse=True)[:candidate_k]
    bm25_rank = {doc_ids[i]: rank for rank, i in enumerate(bm25_top_indices)}
    bm25_lookup = {doc_ids[i]: (documents[i], metadatas[i]) for i in bm25_top_indices}

    all_ids = set(vector_rank) | set(bm25_rank)
    fused_scores = {
        doc_id: (
            alpha * (1.0 / (_RRF_K + vector_rank[doc_id])) if doc_id in vector_rank else 0.0
        )
        + (
            (1 - alpha) * (1.0 / (_RRF_K + bm25_rank[doc_id])) if doc_id in bm25_rank else 0.0
        )
        for doc_id in all_ids
    }
    ranked_ids = sorted(all_ids, key=lambda i: fused_scores[i], reverse=True)[:top_k]
    max_score = max(fused_scores.values(), default=1.0) or 1.0

    chunks: list[RetrievedChunk] = []
    for doc_id in ranked_ids:
        if doc_id in vector_lookup:
            text, meta, distance = vector_lookup[doc_id]
        else:
            text, meta = bm25_lookup[doc_id]
            # 纯 BM25 命中没有真实 cosine distance，用融合分数折算一个相对值仅用于排序展示，
            # 不代表真正的向量距离
            distance = 1.0 - (fused_scores[doc_id] / max_score)
        chunks.append(
            RetrievedChunk(
                text=text,
                source=str(meta["source"]),
                page_number=int(meta["page_number"]),
                chunk_id=str(meta["chunk_id"]),
                distance=float(distance),
            )
        )
    return chunks


def print_results(question: str, chunks: list[RetrievedChunk]) -> None:
    """打印检索结果。"""
    print(f"Question: {question}")
    print(f"Retrieved chunks: {len(chunks)}")
    for index, chunk in enumerate(chunks, start=1):
        preview = " ".join(chunk.text.split())
        if len(preview) > 220:
            preview = f"{preview[:220]}..."
        print(
            f"\n[{index}] source={chunk.source} "
            f"page={chunk.page_number} chunk={chunk.chunk_id} "
            f"distance={chunk.distance:.4f}"
        )
        print(preview)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Retrieve relevant chunks from ChromaDB for a question."
    )
    parser.add_argument("question", help="User question.")
    parser.add_argument(
        "--persist-dir", type=Path, default=Path(".chroma"),
        help="ChromaDB persist directory. Default: .chroma",
    )
    parser.add_argument(
        "--model-path", type=Path, default=DEFAULT_MODEL_PATH,
        help=f"BGE-M3 local model directory. Default: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--collection-name", default=DEFAULT_COLLECTION_NAME,
        help=f"ChromaDB collection name. Default: {DEFAULT_COLLECTION_NAME}",
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve. Default: {DEFAULT_TOP_K}",
    )
    return parser.parse_args()


def main() -> None:
    """从命令行运行检索。"""
    args = parse_args()
    chunks = search_chunks(
        question=args.question,
        persist_dir=args.persist_dir,
        model_path=args.model_path,
        collection_name=args.collection_name,
        top_k=args.top_k,
    )
    print_results(question=args.question, chunks=chunks)


if __name__ == "__main__":
    main()
