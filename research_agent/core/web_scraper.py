"""
web_scraper -- 网页正文抓取（博客/文章 URL → Markdown）

职责：给一个 URL，抓取并提取正文（去掉导航/广告/评论等噪音），转成
  Markdown，复用 ingest 流水线的 chunk/embedding/入库逻辑。
设计意图：
  trafilatura 专门做正文提取（boilerplate removal），比直接拿 HTML 全文
  去切块的噪声小得多。metadata（标题/作者/日期）和正文分两次调用提取——
  extract_metadata 只解析 HTML head/结构化数据，不跑正文提取算法，
  两者职责不同，没必要合并成一次重量级调用。
"""

from __future__ import annotations

from pathlib import Path

import trafilatura

from research_agent.core.ingest import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MODEL_PATH,
    build_chunks_from_markdown,
    embed_chunks,
    load_embedding_model,
    write_chunks_to_chroma,
)


def scrape_url(url: str) -> dict:
    """抓取网页正文，返回 {title, content_markdown, url, author, date}。"""
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        raise ValueError(f"Failed to fetch URL: {url}")

    content_markdown = trafilatura.extract(downloaded, output_format="markdown", url=url)
    if not content_markdown or not content_markdown.strip():
        raise ValueError(f"No extractable content found at: {url}")

    metadata = trafilatura.extract_metadata(downloaded)

    return {
        "title": (metadata.title if metadata else None) or url,
        "content_markdown": content_markdown,
        "url": url,
        "author": metadata.author if metadata else None,
        "date": metadata.date if metadata else None,
    }


def scrape_and_ingest(
    url: str,
    persist_dir: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[int, dict]:
    """抓取 URL 并直接入库，返回 (写入的 chunk 数量, scrape 元数据)。"""
    scraped = scrape_url(url)

    chunks = build_chunks_from_markdown(
        markdown_text=scraped["content_markdown"],
        source=url,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        return 0, scraped

    model = load_embedding_model(model_path)
    embeddings = embed_chunks(chunks=chunks, model=model, batch_size=batch_size)
    written = write_chunks_to_chroma(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=persist_dir,
        collection_name=collection_name,
        extra_metadata={
            "url": url,
            "title": scraped["title"],
            "author": scraped["author"] or "",
            "date": scraped["date"] or "",
        },
    )
    return written, scraped


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Scrape a URL and preview/ingest the content.")
    parser.add_argument("url", help="URL to scrape")
    parser.add_argument(
        "--persist-dir", type=Path, default=None,
        help="ChromaDB 持久化目录；不传则只预览，不入库。",
    )
    args = parser.parse_args()

    if args.persist_dir is None:
        scraped = scrape_url(args.url)
        print(f"Title: {scraped['title']}")
        print(f"Author: {scraped['author']}")
        print(f"Date: {scraped['date']}")
        print(f"Content length: {len(scraped['content_markdown'])} chars")
        print(scraped["content_markdown"][:500])
    else:
        written, scraped = scrape_and_ingest(args.url, persist_dir=args.persist_dir)
        print(f"Title: {scraped['title']}")
        print(f"Stored {written} chunks to {args.persist_dir}")
