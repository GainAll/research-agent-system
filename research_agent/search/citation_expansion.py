"""
citation_expansion -- 从种子论文沿引文链扩展候选论文（A4 引文链追踪）

职责：给定知识库里已有的种子论文（按 arXiv ID），通过 Semantic Scholar 的
  references（这篇论文引用了谁）和 citations（谁引用了这篇论文）接口，
  扩展出候选论文列表——帮助发现关键词搜索覆盖不到、但学术上紧密相关的工作。
设计意图：
  种子论文用 "ARXIV:<id>" 形式直接作为 Semantic Scholar 的 paper_id 查询，
  不需要额外做 arXiv→S2 ID 的搜索匹配，准确且省一次 API 调用。
  references 偏向"这篇论文的方法基础"（往回看），citations 偏向"后续受影响的
  新工作"（往前看），两个方向都拉，调用方（CLI/API）自行决定要不要批量下载。
"""

from __future__ import annotations

import sys

from research_agent.search import semantic_scholar
from research_agent.search.models import PaperResult, dedupe_papers


def expand_from_seed(arxiv_id: str, limit_per_direction: int = 10) -> list[PaperResult]:
    """从一篇种子论文（按 arXiv ID）出发，拉取它的参考文献和被引文献。"""
    paper_id = f"ARXIV:{arxiv_id}"
    results: list[PaperResult] = []

    try:
        results.extend(semantic_scholar.get_references(paper_id, limit=limit_per_direction))
    except Exception as exc:
        print(f"[citation_expansion] get_references failed for {arxiv_id}: {exc}", file=sys.stderr)

    try:
        results.extend(semantic_scholar.get_citations(paper_id, limit=limit_per_direction))
    except Exception as exc:
        print(f"[citation_expansion] get_citations failed for {arxiv_id}: {exc}", file=sys.stderr)

    return results


def expand_from_seeds(
    arxiv_ids: list[str],
    limit_per_direction: int = 10,
    exclude_arxiv_ids: set[str] | None = None,
) -> list[PaperResult]:
    """从多篇种子论文扩展，合并去重，并排除已经在知识库里的论文（避免重复下载）。"""
    all_results: list[PaperResult] = []
    for arxiv_id in arxiv_ids:
        all_results.extend(expand_from_seed(arxiv_id, limit_per_direction))

    deduped = dedupe_papers(all_results)
    exclude = exclude_arxiv_ids or set()
    return [p for p in deduped if p.arxiv_id not in exclude]


if __name__ == "__main__":
    import argparse
    import json
    from dataclasses import asdict

    parser = argparse.ArgumentParser(
        description="Expand candidate papers via citation chains from seed arXiv papers."
    )
    parser.add_argument("--arxiv-ids", nargs="+", required=True, help="Seed arXiv IDs")
    parser.add_argument("--limit", type=int, default=10, help="Max results per direction per seed")
    args = parser.parse_args()

    papers = expand_from_seeds(args.arxiv_ids, limit_per_direction=args.limit)
    print(json.dumps([asdict(p) for p in papers], ensure_ascii=False, indent=2))
