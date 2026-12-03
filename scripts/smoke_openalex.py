#!/usr/bin/env python3
"""spec-005 OpenAlex 真实冒烟脚本（手动跑，需网络）。

用法：.venv/bin/python scripts/smoke_openalex.py "surrogate"
验证 frontier / corpus_3y 两模式真实可用、相关性合理、失败不静默。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

from research_agent.search.search_engine import search_papers


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAlex search smoke test.")
    parser.add_argument("query", help="研究领域，如 surrogate")
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()

    for mode in ("frontier", "corpus_3y"):
        print(f"\n===== mode={mode}  query={args.query!r} =====")
        try:
            papers = search_papers(args.query, mode=mode, limit=args.limit)
        except Exception as exc:
            print(f"FAILED（未静默，已 raise）: {exc}")
            continue
        print(f"返回 {len(papers)} 篇")
        for p in papers:
            print(f"  [{p.mode}] {p.citation_count}引 {p.year} {p.venue or '(无venue)'} | {p.title[:62]}")
            print(f"        oa={p.is_oa} arxiv={p.arxiv_id or '-'} pdf={'有' if p.pdf_url else '无'}")


if __name__ == "__main__":
    main()
