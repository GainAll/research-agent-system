"""
openalex_search -- OpenAlex 学术 API 检索（spec-005）

职责：用 OpenAlex API 检索论文，支持两个模式：
  - frontier：近 6 个月顶刊新工作 + 近 3 年最高被引重要工作（合并去重）
  - corpus_3y：近 3 年相关论文，按引用 top N（综述语料）
设计意图：
  替代失效的 arXiv+Semantic Scholar 双源（旧源分类失效 + S2 限流静默吞错）。
  OpenAlex 免费、无需 key（mailto 进 polite pool，10 req/s、100k/天）、有期刊/引用/
  年份/OA PDF 元数据。失败时 raise，不静默返回空。
  相关性用 title_and_abstract.search（限定标题+摘要）替代宽泛的 search，避免命中元数据。
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta

import requests

from research_agent.search.models import PaperResult, dedupe_papers

OPENALEX_BASE = "https://api.openalex.org/works"
# polite pool：加 mailto 提升限额。可由环境变量覆盖（建议填真实邮箱）。
MAILTO = os.getenv("OPENALEX_MAILTO", "research-agent@example.com")
DEFAULT_USER_AGENT = "research-agent-system/1.0 (openalex)"

# 概念过滤：默认限定 Computer science（C41008148），避免 "surrogate" 等多义词命中医学
# （胰岛素抵抗 surrogate）等无关领域。实测能显著提升 CS 方向相关性。
# 用户研究方向为智能计算/AI/CS，故默认开。可用环境变量 OPENALEX_CONCEPT_FILTER 覆盖
# （设为空字符串则不限定概念，检索其他领域时用）。
DEFAULT_CONCEPT_FILTER = "concepts.id:C41008148"
CONCEPT_FILTER = os.getenv("OPENALEX_CONCEPT_FILTER", DEFAULT_CONCEPT_FILTER)


def _base_filters(query: str) -> list[str]:
    """公共 filter：标题+摘要检索 + 类型限定 + 概念过滤（CS）。"""
    filters = [f"title_and_abstract.search:{query}", "type:article"]
    if CONCEPT_FILTER:
        filters.append(CONCEPT_FILTER)
    return filters

# 顶刊/顶会白名单（智能计算/AI/CS，research.md 3.3）。frontier 模式 (A) 用它过滤顶刊。
# 用 display_name 子串匹配（大小写不敏感），覆盖常见全称变体（如 NeurIPS 全称）。
VENUE_WHITELIST: tuple[str, ...] = (
    # AI/ML 顶会
    "NeurIPS", "Neural Information Processing Systems",
    "ICML", "International Conference on Machine Learning",
    "ICLR", "International Conference on Learning Representations",
    "AAAI", "IJCAI",
    # CV 顶会
    "CVPR", "ICCV", "ECCV",
    # NLP 顶会
    "EMNLP", "NAACL",
    # 数据挖掘/检索（"ACL"/"WWW" 太短易误命中，靠 _venue_matches 边界处理 + 全称）
    "KDD", "SIGIR", "Web Conference",
    # AI/ML 顶刊
    "Pattern Analysis and Machine Intelligence",
    "Journal of Machine Learning Research",
    "Artificial Intelligence",
    # 智能计算/神经网络
    "Neural Networks and Learning Systems",
    "Evolutionary Computation",
    "Cybernetics",
    "Pattern Recognition",
    # 综合顶刊
    "Nature Machine Intelligence", "Nature Communications",
    "PNAS", "Proceedings of the National Academy of Sciences",
    # CS 综合
    "Journal of the ACM", "ACM Computing Surveys",
)

# 短词白名单（≤5 字符）：子串匹配会误命中，用词边界匹配。
# 注意：Nature / Science 不放这里--"Science" 词边界会命中 "Computer Science"、"Materials Science"；
# "Nature" 词边界虽不命中 "Natural" 但会命中 "Nature Communications"（这是要的）。
# 为精确，Nature/Science 在 _venue_matches 里用前缀匹配单独处理。
_SHORT_WORD_VENUES: tuple[str, ...] = ("NeurIPS", "ICML", "ICLR", "AAAI", "IJCAI",
                                       "CVPR", "ICCV", "ECCV", "EMNLP", "NAACL",
                                       "KDD", "SIGIR", "ACL", "WWW", "PNAS", "JMLR")


def _venue_matches(venue: str) -> bool:
    """白名单匹配。

    - Nature / Science 正刊及子刊：前缀匹配（Nature / Nature MI / Science / Science Advances），
      避免命中 "Computer Science"、"Materials Science"。
    - 其他短词：词边界匹配。
    - 长词：子串匹配。
    """
    if not venue:
        return False
    v = venue.lower()
    # Nature / Science 顶刊前缀匹配
    if re.match(r"^nature(?:\s|$)", v) or re.match(r"^science(?:\s|$|\()", v):
        return True
    # 短词：词边界匹配
    for w in _SHORT_WORD_VENUES:
        if re.search(rf"(?<![a-z0-9]){re.escape(w.lower())}(?![a-z0-9])", v):
            return True
    # 长词：子串匹配
    for w in VENUE_WHITELIST:
        if len(w) > 5 and w.lower() in v:
            return True
    return False


def _restore_abstract(inverted_index: dict | None) -> str:
    """OpenAlex abstract_inverted_index（{word: [positions]}）还原为文本。"""
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)


_ARXIV_RE = re.compile(
    r"arxiv(?:\.org/(?:pdf|abs)/|\.)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE
)


def _extract_arxiv_id(work: dict) -> str | None:
    """从 OpenAlex work 的 doi / locations 里提取 arxiv_id。"""
    doi = work.get("doi") or ""
    m = _ARXIV_RE.search(doi)
    if m:
        return m.group(1)
    for loc in work.get("locations") or []:
        for url in (loc.get("pdf_url"), loc.get("landing_page_url")):
            if url:
                m = _ARXIV_RE.search(url)
                if m:
                    return m.group(1)
    return None


def _parse_work(work: dict, mode: str) -> PaperResult:
    """OpenAlex work -> PaperResult。"""
    source_info = (work.get("primary_location") or {}).get("source") or {}
    oa = work.get("open_access") or {}
    authors = [
        (a.get("author") or {}).get("display_name", "")
        for a in (work.get("authorships") or [])[:10]
    ]
    authors = [a for a in authors if a]
    openalex_id = (work.get("id") or "").rsplit("/", 1)[-1]
    return PaperResult(
        title=work.get("title") or "",
        authors=authors,
        year=work.get("publication_year") or 0,
        abstract=_restore_abstract(work.get("abstract_inverted_index")),
        citation_count=work.get("cited_by_count") or 0,
        source="openalex",
        paper_id=openalex_id,
        pdf_url=oa.get("oa_url"),
        arxiv_id=_extract_arxiv_id(work),
        mode=mode,
        venue=source_info.get("display_name") or "",
        is_oa=bool(oa.get("is_oa")),
        venue_type=source_info.get("type") or "",
    )


def _query_openalex(filters: list[str], sort: str, limit: int) -> list[dict]:
    """调 OpenAlex /works。失败 raise（不静默返回空）。"""
    params = {
        "filter": ",".join(filters),
        "sort": sort,
        "per-page": min(max(limit, 1), 50),
        "mailto": MAILTO,
    }
    resp = requests.get(
        OPENALEX_BASE,
        params=params,
        headers={"User-Agent": DEFAULT_USER_AGENT},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("results", []) or []


def search_openalex(query: str, mode: str, limit: int = 15) -> list[PaperResult]:
    """OpenAlex 检索。mode: "frontier" | "corpus_3y"。失败 raise。"""
    if mode == "frontier":
        return _search_frontier(query, limit)
    if mode == "corpus_3y":
        return _search_corpus_3y(query, limit)
    raise ValueError(f"Unknown mode: {mode}")


def _search_frontier(query: str, limit: int) -> list[PaperResult]:
    """前沿精选：(A) 近 6 个月顶刊新工作 + (B) 近 3 年最高被引重要工作。

    (A) 看"最近什么能发"（顶刊新论文），(B) 看"近年最重要"（高被引）。
    (A) 失败可容忍（返回 B 的结果，不静默空）；(B) 失败 raise（整体失败）。
    """
    today = datetime.now()
    six_mo_ago = (today - timedelta(days=180)).strftime("%Y-%m-%d")
    cy = today.year

    # (A) 近 6 个月，按日期降序；多取再白名单过滤顶刊
    recent_top: list[PaperResult] = []
    try:
        recent_works = _query_openalex(
            _base_filters(query) + [f"from_publication_date:{six_mo_ago}"],
            sort="publication_date:desc",
            limit=limit * 3,
        )
        recent = [_parse_work(w, "frontier") for w in recent_works]
        recent_top = [p for p in recent if _venue_matches(p.venue)][:limit]
    except requests.RequestException:
        # (A) 失败容忍：下面 (B) 若成功则返回 (B)，(B) 也失败则整体 raise
        pass

    # (B) 近 3 年最高被引（高被引即"近年最重要"），不用白名单
    important_works = _query_openalex(
        _base_filters(query) + [f"publication_year:{cy - 2}-{cy}"],
        sort="cited_by_count:desc",
        limit=limit,
    )
    important = [_parse_work(w, "frontier") for w in important_works]

    return dedupe_papers(recent_top + important)[: max(limit, 20)]


def _search_corpus_3y(query: str, limit: int) -> list[PaperResult]:
    """三年综述语料：近 3 年，按引用降序取 top N。综述要覆盖广，不用白名单。"""
    cy = datetime.now().year
    works = _query_openalex(
        _base_filters(query) + [f"publication_year:{cy - 2}-{cy}"],
        sort="cited_by_count:desc",
        limit=limit,
    )
    return dedupe_papers([_parse_work(w, "corpus_3y") for w in works])


if __name__ == "__main__":
    import argparse
    import json
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description="Search papers via OpenAlex.")
    parser.add_argument("query", help="Research topic / query")
    parser.add_argument("--mode", default="frontier", choices=["frontier", "corpus_3y"])
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()
    papers = search_openalex(args.query, mode=args.mode, limit=args.limit)
    print(json.dumps([asdict(p) for p in papers], ensure_ascii=False, indent=2))
