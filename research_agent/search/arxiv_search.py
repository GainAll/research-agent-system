"""
arxiv_search -- arXiv API 按关键词搜索论文

[DEPRECATED spec-005] 本模块不再被 /search 调用。spec-005 起 /search 改用 OpenAlex
  单源检索（OpenAlex 已收录 arXiv 预印本）。文件保留一版便于回退。

职责：把 arXiv 的 query 接口（而非 fetch_papers.py 原来硬编码的 id_list）
  封装成统一的 PaperResult 列表。
设计意图：
  arXiv 不返回引用数，citation_count 统一记 0——排序"热点/经典"时
  citation_count 主要靠 Semantic Scholar 那一路提供，arXiv 这一路重点
  补全 Semantic Scholar 覆盖不到的最新论文（"latest" 策略）。
"""

from __future__ import annotations

import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from research_agent.search.models import PaperResult

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
ARXIV_RATE_LIMIT_SECONDS = 3.0


def _parse_entry(entry: ET.Element, category: str) -> PaperResult:
    title_el = entry.find("atom:title", ATOM_NS)
    title = " ".join(title_el.text.split()) if title_el is not None and title_el.text else ""

    summary_el = entry.find("atom:summary", ATOM_NS)
    abstract = " ".join(summary_el.text.split()) if summary_el is not None and summary_el.text else ""

    authors = [
        name_el.text.strip()
        for author in entry.findall("atom:author", ATOM_NS)
        if (name_el := author.find("atom:name", ATOM_NS)) is not None and name_el.text
    ]

    published_el = entry.find("atom:published", ATOM_NS)
    year = int(published_el.text[:4]) if published_el is not None and published_el.text else 0

    id_el = entry.find("atom:id", ATOM_NS)
    # arXiv id 形如 http://arxiv.org/abs/1706.03762v5，去掉版本号后缀
    arxiv_id = id_el.text.rsplit("/", 1)[-1].rsplit("v", 1)[0] if id_el is not None and id_el.text else ""

    pdf_url = None
    for link in entry.findall("atom:link", ATOM_NS):
        if link.get("title") == "pdf":
            pdf_url = link.get("href")
            break
    if not pdf_url and arxiv_id:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    return PaperResult(
        title=title,
        authors=authors,
        year=year,
        abstract=abstract,
        citation_count=0,
        source="arxiv",
        paper_id=arxiv_id,
        pdf_url=pdf_url,
        arxiv_id=arxiv_id,
        category=category,
    )


def search_arxiv(
    query: str,
    max_results: int = 10,
    sort_by: str = "relevance",
    category: str = "",
) -> list[PaperResult]:
    """按关键词搜索 arXiv。sort_by: "relevance" | "submittedDate"。"""
    # arXiv 的 search_query 默认把空格拆成 OR 查询（"AI agent" -> "AI OR agent"），
    # 多词查询加引号强制精确短语匹配，单词查询不受影响
    search_term = f'"{query}"' if " " in query else query
    params = {
        "search_query": f"all:{search_term}",
        "sortBy": sort_by,
        "sortOrder": "descending",
        "max_results": max_results,
    }
    url = f"{ARXIV_API_URL}?{urllib.parse.urlencode(params)}"

    request = urllib.request.Request(url, headers={"User-Agent": "research-agent-system/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        xml_data = response.read().decode("utf-8")

    # arXiv 接口限速建议：连续请求间隔 >= 3s
    time.sleep(ARXIV_RATE_LIMIT_SECONDS)

    root = ET.fromstring(xml_data)
    return [_parse_entry(entry, category) for entry in root.findall("atom:entry", ATOM_NS)]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Search arXiv for papers by query.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--max-results", type=int, default=10)
    parser.add_argument("--sort-by", default="relevance", choices=["relevance", "submittedDate"])
    args = parser.parse_args()

    for paper in search_arxiv(args.query, max_results=args.max_results, sort_by=args.sort_by):
        print(f"[{paper.year}] {paper.title} ({paper.arxiv_id})")
