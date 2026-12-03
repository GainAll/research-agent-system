"""
semantic_scholar -- Semantic Scholar Graph API 封装

[spec-005] 本模块不再被 /search 调用（改用 OpenAlex，规避 S2 限流静默吞错）。
  但 citation_expansion 仍依赖本模块做引用扩展，故保留。如需彻底移除，需先改造
  citation_expansion 改用 OpenAlex。

职责：搜索论文、查询详情、查询引用/被引关系，统一转换成 PaperResult。
设计意图：
  无 API key 时 Semantic Scholar 限速到每秒约 1 请求，且偶尔会因共享 IP
  返回 429——所以每次请求前 sleep，并对 429 做指数退避重试，而不是直接抛错，
  避免"批量搜索"场景下偶发限速就整体失败。
"""

from __future__ import annotations

import sys
import time

import requests

from research_agent.search.models import PaperResult

BASE_URL = "https://api.semanticscholar.org/graph/v1"
SEARCH_FIELDS = "paperId,title,year,citationCount,abstract,externalIds,openAccessPdf,authors"
RATE_LIMIT_SECONDS = 1.0
MAX_RETRIES = 3


def _get(path: str, params: dict) -> dict:
    """带限速 + 429 退避重试的 GET 请求。"""
    url = f"{BASE_URL}/{path}"
    last_exc: Exception | None = None
    rate_limited = False

    for attempt in range(MAX_RETRIES):
        time.sleep(RATE_LIMIT_SECONDS)
        try:
            response = requests.get(url, params=params, timeout=20)
            if response.status_code == 429:
                rate_limited = True
                backoff = RATE_LIMIT_SECONDS * (2 ** attempt) + 1
                print(f"[semantic_scholar] Rate limited, retrying in {backoff:.0f}s...", file=sys.stderr)
                time.sleep(backoff)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_exc = exc
            continue

    if rate_limited:
        raise RuntimeError(
            f"Semantic Scholar rate limit (429) persisted after {MAX_RETRIES} retries. "
            "Consider applying for an API key for higher rate limits."
        )
    raise RuntimeError(f"Semantic Scholar request failed after {MAX_RETRIES} retries: {last_exc}")


def _to_paper_result(item: dict, category: str = "") -> PaperResult:
    """把 Semantic Scholar 的 paper 字段映射成统一的 PaperResult。"""
    external_ids = item.get("externalIds") or {}
    open_access = item.get("openAccessPdf") or {}
    authors = [a.get("name", "") for a in (item.get("authors") or [])]

    return PaperResult(
        title=item.get("title") or "",
        authors=authors,
        year=item.get("year") or 0,
        abstract=item.get("abstract") or "",
        citation_count=item.get("citationCount") or 0,
        source="semantic_scholar",
        paper_id=item.get("paperId") or "",
        pdf_url=open_access.get("url"),
        arxiv_id=external_ids.get("ArXiv"),
        category=category,
    )


def search_papers(
    query: str,
    limit: int = 10,
    year_filter: str | None = None,
    category: str = "",
) -> list[PaperResult]:
    """搜索论文。year_filter 形如 "2023-2026" 或 "2026"（Semantic Scholar 的 year 参数语法）。"""
    params = {"query": query, "limit": limit, "fields": SEARCH_FIELDS}
    if year_filter:
        params["year"] = year_filter

    data = _get("paper/search", params)
    return [_to_paper_result(item, category) for item in data.get("data", [])]


def get_paper_details(paper_id: str) -> PaperResult:
    """获取单篇论文详情。"""
    data = _get(f"paper/{paper_id}", {"fields": SEARCH_FIELDS})
    return _to_paper_result(data)


def _relation_fields(prefix: str) -> str:
    """给 references/citations 接口的嵌套字段加前缀，如 "citedPaper.title"。"""
    return ",".join(f"{prefix}.{field}" for field in SEARCH_FIELDS.split(","))


def get_references(paper_id: str, limit: int = 20) -> list[PaperResult]:
    """获取该论文引用的参考文献列表。"""
    data = _get(
        f"paper/{paper_id}/references",
        {"fields": _relation_fields("citedPaper"), "limit": limit},
    )
    results = []
    for item in data.get("data", []):
        cited = item.get("citedPaper")
        if cited:
            results.append(_to_paper_result(cited))
    return results


def get_citations(paper_id: str, limit: int = 20) -> list[PaperResult]:
    """获取引用了该论文的文献列表（被引）。"""
    data = _get(
        f"paper/{paper_id}/citations",
        {"fields": _relation_fields("citingPaper"), "limit": limit},
    )
    results = []
    for item in data.get("data", []):
        citing = item.get("citingPaper")
        if citing:
            results.append(_to_paper_result(citing))
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Search Semantic Scholar for papers.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    for paper in search_papers(args.query, limit=args.limit):
        print(f"[{paper.year}] {paper.title} (citations={paper.citation_count}, arxiv={paper.arxiv_id})")
