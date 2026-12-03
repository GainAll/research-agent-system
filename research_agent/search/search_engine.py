"""
search_engine -- 统一搜索入口（spec-005 起改用 OpenAlex）

职责：统一搜索入口，委托给 openalex_search。
设计意图：
  spec-005 前用 arXiv+Semantic Scholar 双源 + 四策略（classic/trending/latest/comprehensive），
  但分类失效（按策略来源打标而非内容）+ S2 限流静默吞错。spec-005 起改用 OpenAlex 单源 +
  两模式（frontier/corpus_3y），失败 raise 不静默。
  旧的 arxiv_search / query_planner 不再被本模块调用（文件保留一版便于回退）；
  semantic_scholar 仍被 citation_expansion 使用，保留。
"""

from __future__ import annotations

from research_agent.search.models import PaperResult
from research_agent.search.openalex_search import search_openalex


def search_papers(query: str, mode: str = "frontier", limit: int = 15) -> list[PaperResult]:
    """统一搜索入口。mode: "frontier" | "corpus_3y"。失败 raise（不静默返回空）。"""
    return search_openalex(query, mode=mode, limit=limit)


if __name__ == "__main__":
    import argparse
    import json
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description="Unified paper search via OpenAlex.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--mode", default="frontier", choices=["frontier", "corpus_3y"])
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()
    papers = search_papers(args.query, mode=args.mode, limit=args.limit)
    print(json.dumps([asdict(p) for p in papers], ensure_ascii=False, indent=2))
