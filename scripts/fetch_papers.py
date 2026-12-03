"""
fetch_papers -- 从 arXiv 搜索并下载演示用论文 PDF

职责：按三个研究方向从 arXiv API 搜索论文并下载 PDF，为 demo 准备知识库数据。
设计意图：
  下载完成后同时写一份 manifest.json（文件名 → arxiv_id/arxiv_url/title），
  这样 ingest 时可以把 arxiv_url 写进 chunk metadata，前端引用列表才能跳转回
  arXiv 原文页面，而不是只能在本地下载 PDF——manifest 是"下载脚本"和
  "入库脚本"之间的数据契约，不靠文件名猜测来源。
使用方式：
  python scripts/fetch_papers.py                  # 下载所有方向（fallback 模式）
  python scripts/fetch_papers.py --output-dir papers
  python scripts/fetch_papers.py --query "AI Agent" --mode frontier
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

# 脚本以 `python scripts/fetch_papers.py` 方式直接运行时，sys.path[0] 是 scripts/
# 而不是项目根目录，需要手动把根目录加入 sys.path 才能 import research_agent.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


ARXIV_API_URL = "http://export.arxiv.org/api/query"
DEFAULT_OUTPUT_DIR = Path("papers")
MANIFEST_FILENAME = "manifest.json"

# 三个研究方向的搜索配置：查询词 + 目标 arXiv ID 列表（优先精确下载）
PAPER_GROUPS: list[dict] = [
    {
        "direction": "LLM 经典/里程碑",
        "arxiv_ids": [
            "1706.03762",  # Attention Is All You Need (Transformer)
            "2302.13971",  # LLaMA
            "2307.09288",  # LLaMA 2
        ],
    },
    {
        "direction": "多模态 VLM",
        "arxiv_ids": [
            "2103.00020",  # CLIP (Learning Transferable Visual Models)
            "2304.08485",  # LLaVA (Visual Instruction Tuning)
            "2310.03744",  # LLaVA-1.5
        ],
    },
    {
        "direction": "AI Agent 评估",
        "arxiv_ids": [
            "2210.03629",  # ReAct: Synergizing Reasoning and Acting
            "2308.03688",  # AgentBench
            "2305.14318",  # ToolBench (Gorilla)
        ],
    },
]

# 演示问题
DEMO_QUESTIONS = [
    "Transformer 的自注意力机制如何解决长距离依赖问题？",
    "当前 AI Agent 在工具调用方面的主要挑战是什么？",
    "视觉语言模型的主流架构有哪些？CLIP 和 LLaVA 各有什么特点？",
]


def fetch_paper_metadata(arxiv_id: str) -> dict | None:
    """通过 arXiv API 获取论文元数据。"""
    params = urllib.parse.urlencode({"id_list": arxiv_id, "max_results": 1})
    url = f"{ARXIV_API_URL}?{params}"

    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            xml_data = resp.read().decode("utf-8")
    except Exception as exc:
        print(f"  [WARN] Failed to fetch metadata for {arxiv_id}: {exc}")
        return None

    root = ET.fromstring(xml_data)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entry = root.find("atom:entry", ns)
    if entry is None:
        return None

    title_el = entry.find("atom:title", ns)
    title = " ".join(title_el.text.split()) if title_el is not None and title_el.text else arxiv_id

    pdf_link = None
    for link in entry.findall("atom:link", ns):
        if link.get("title") == "pdf":
            pdf_link = link.get("href")
            break

    if not pdf_link:
        pdf_link = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    return {"arxiv_id": arxiv_id, "title": title, "pdf_url": pdf_link}


def download_pdf(pdf_url: str, output_path: Path) -> bool:
    """下载 PDF 文件。"""
    if output_path.exists() and output_path.stat().st_size > 1000:
        print(f"  [SKIP] Already exists: {output_path.name}")
        return True

    try:
        req = urllib.request.Request(pdf_url, headers={"User-Agent": "research-agent-demo/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        output_path.write_bytes(data)
        size_mb = len(data) / (1024 * 1024)
        print(f"  [OK] {output_path.name} ({size_mb:.1f} MB)")
        return True
    except Exception as exc:
        print(f"  [FAIL] {output_path.name}: {exc}")
        return False


def sanitize_filename(title: str, arxiv_id: str) -> str:
    """从论文标题生成安全的文件名。"""
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)
    safe = "_".join(safe.split())[:80]
    return f"{arxiv_id.replace('/', '_')}_{safe}.pdf"


def download_search_results(
    results: list,
    output_dir: Path,
    manifest: dict[str, dict[str, str]],
) -> tuple[int, int]:
    """下载搜索引擎返回的 PaperResult 列表，更新 manifest。

    Semantic Scholar 的结果不一定有开放访问 PDF（openAccessPdf 可能为空），
    这种论文直接跳过下载——manifest 不收录没有本地 PDF 的条目，
    避免下游 ingest 时找不到文件。
    """
    total = 0
    success = 0

    for paper in results:
        total += 1
        if not paper.pdf_url:
            print(f"  [SKIP] No PDF URL available: {paper.title}")
            continue

        file_id = paper.arxiv_id or paper.paper_id
        filename = sanitize_filename(paper.title, file_id)
        output_path = output_dir / filename
        print(f"  Downloading: {paper.title} ({paper.source}, {paper.category})")

        if download_pdf(paper.pdf_url, output_path):
            success += 1
            manifest[filename] = {
                "arxiv_id": paper.arxiv_id or "",
                "arxiv_url": f"https://arxiv.org/abs/{paper.arxiv_id}" if paper.arxiv_id else "",
                "title": paper.title,
                "source": paper.source,
                "category": paper.category,
                "citation_count": paper.citation_count,
                "year": paper.year,
            }
        # 对下载源（arxiv.org / 各开放访问镜像）保持基本礼貌限速
        time.sleep(1)

    return success, total


def load_manifest(output_dir: Path) -> dict[str, dict[str, str]]:
    """读取已有 manifest，增量更新时保留之前下载的条目。"""
    manifest_path = output_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def save_manifest(output_dir: Path, manifest: dict[str, dict[str, str]]) -> None:
    """把 filename → {arxiv_id, arxiv_url, title} 写入 manifest.json。

    ingest 端点按 PDF 文件名查这个 manifest，命中则把 arxiv_url 写进
    chunk metadata；本地上传（无 arXiv 来源）的文档查不到，直接跳过即可。
    """
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_query_mode(output_dir: Path, query: str, mode: str, limit: int) -> None:
    """新模式：按领域关键词搜索（OpenAlex）并下载。mode: frontier | corpus_3y。"""
    from research_agent.search.search_engine import search_papers

    manifest = load_manifest(output_dir)

    print(f"\n{'='*60}")
    print(f"Query: {query} | Mode: {mode} | Limit: {limit}")
    print(f"{'='*60}")

    results = search_papers(query, mode=mode, limit=limit)
    print(f"Found {len(results)} candidate papers.")

    success, total = download_search_results(results, output_dir, manifest)
    save_manifest(output_dir, manifest)

    print(f"\n{'='*60}")
    print(f"Done: {success}/{total} papers downloaded to {output_dir}")
    print(f"Manifest written to {output_dir / MANIFEST_FILENAME}")
    print(f"{'='*60}")


def run_arxiv_id_mode(output_dir: Path) -> None:
    """原有模式（fallback）：按硬编码的 arXiv ID 列表下载固定演示论文。"""
    manifest = load_manifest(output_dir)

    total = 0
    success = 0

    for group in PAPER_GROUPS:
        direction = group["direction"]
        print(f"\n{'='*60}")
        print(f"Direction: {direction}")
        print(f"{'='*60}")

        for arxiv_id in group["arxiv_ids"]:
            total += 1
            print(f"\n  Fetching metadata for {arxiv_id}...")
            metadata = fetch_paper_metadata(arxiv_id)
            if not metadata:
                print(f"  [WARN] Could not get metadata for {arxiv_id}, trying direct download...")
                metadata = {
                    "arxiv_id": arxiv_id,
                    "title": arxiv_id,
                    "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                }

            filename = sanitize_filename(metadata["title"], arxiv_id)
            output_path = output_dir / filename
            print(f"  Title: {metadata['title']}")

            if download_pdf(metadata["pdf_url"], output_path):
                success += 1
                # arxiv_url 用摘要页（/abs/）而不是 PDF 直链——前端引用跳转
                # 落到有标题、作者、摘要的页面，比直接弹 PDF 更适合面试展示
                manifest[filename] = {
                    "arxiv_id": arxiv_id,
                    "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}",
                    "title": metadata["title"],
                }

            # arXiv rate limit: 3 seconds between requests
            time.sleep(3)

    save_manifest(output_dir, manifest)

    print(f"\n{'='*60}")
    print(f"Done: {success}/{total} papers downloaded to {output_dir}")
    print(f"Manifest written to {output_dir / MANIFEST_FILENAME}")
    print(f"{'='*60}")

    print("\nDemo questions:")
    for i, q in enumerate(DEMO_QUESTIONS, 1):
        print(f"  {i}. {q}")

    print(f"\nNext step: ingest papers into ChromaDB:")
    print(f"  for f in {output_dir}/*.pdf; do")
    print(f'    .venv/bin/python -m research_agent.core.ingest "$f" --persist-dir .chroma')
    print(f"  done")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download papers from arXiv / Semantic Scholar.")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--query", default=None,
        help="按领域关键词搜索下载（不传则 fallback 到硬编码 arXiv ID 列表）。",
    )
    parser.add_argument(
        "--mode", default="frontier",
        choices=["frontier", "corpus_3y"],
        help="搜索模式，仅在 --query 模式下生效。frontier=前沿精选，corpus_3y=三年综述语料。默认: frontier",
    )
    parser.add_argument(
        "--limit", type=int, default=10,
        help="每种策略返回的最大论文数，仅在 --query 模式下生效。默认: 10",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.query:
        run_query_mode(output_dir, query=args.query, mode=args.mode, limit=args.limit)
    else:
        run_arxiv_id_mode(output_dir)


if __name__ == "__main__":
    main()
