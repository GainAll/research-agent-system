"""
models -- 论文搜索结果的统一数据结构

职责：定义跨数据源共用的 PaperResult。spec-005 起主数据源为 OpenAlex，
  旧的 category（classic/trending/latest）改为 mode（frontier/corpus_3y）。
设计意图：
  search_engine 把不同 API 的响应都转换成这一种结构，下游（fetch_papers、
  /search 端点、前端）只需要认识 PaperResult，不需要关心论文具体来自哪个数据源。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PaperResult:
    """统一的论文搜索结果（不可变）。"""

    title: str
    authors: list[str]
    year: int
    abstract: str
    citation_count: int
    source: str  # "openalex" | "arxiv" | "semantic_scholar"（后两者已废弃）
    paper_id: str  # OpenAlex Work ID / arxiv_id / S2 paperId
    pdf_url: str | None
    arxiv_id: str | None
    # spec-005：检索模式替代旧 category。frontier=前沿精选，corpus_3y=三年综述语料
    mode: str  # "frontier" | "corpus_3y"
    venue: str = ""  # 期刊/会议名（OpenAlex primary_location.source.display_name）
    is_oa: bool = False  # 是否开放获取
    venue_type: str = ""  # journal / conference / repository 等


def dedupe_papers(papers: list[PaperResult]) -> list[PaperResult]:
    """按 arxiv_id（没有则按标题小写）去重，保留第一次出现的 mode 标签。

    search_engine（多子查询合并）和 citation_expansion（多种子合并）都需要这个，
    放在 models.py 里避免两边互相 import 对方模块。
    """
    seen: set[str] = set()
    deduped: list[PaperResult] = []
    for paper in papers:
        key = paper.arxiv_id or paper.title.strip().lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(paper)
    return deduped
