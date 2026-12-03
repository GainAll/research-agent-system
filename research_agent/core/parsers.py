"""
parsers -- 多格式文件解析分发器

职责：把任意文件格式统一转换成 Markdown 文本，作为 ingest 流水线的统一入口。
设计意图：
  PDF 走 Docling（能处理表格/公式/多栏排版，比 PyMuPDF 的纯文本提取质量更高），
  Docling 失败时（如依赖缺失、文档损坏）自动 fallback 到现有的 PyMuPDF 路径，
  保证旧的 build_chunks 行为不被破坏。
  非 PDF 格式（DOCX/PPTX/XLSX/CSV/HTML/图片）统一交给 MarkItDown，
  它内部已经做好了格式分发，不需要我们逐个实现。
  Docling 和 MarkItDown 都是重依赖（涉及 OCR/版式模型），延迟到函数内部 import，
  避免拖慢只用 PyMuPDF 路径时的启动速度。
"""

from __future__ import annotations

import sys
from pathlib import Path

SUPPORTED_MARKITDOWN_SUFFIXES = {
    ".docx", ".pptx", ".xlsx", ".csv", ".html", ".htm",
    ".jpg", ".jpeg", ".png",
}


def parse_pdf_with_docling(file_path: Path) -> str:
    """Docling 解析 PDF，失败时 fallback 到 PyMuPDF（保证旧链路始终可用）。"""
    try:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(file_path))
        markdown_text = result.document.export_to_markdown()
        if markdown_text.strip():
            return markdown_text
    except Exception as exc:
        print(f"[parsers] Docling failed for {file_path.name}, falling back to PyMuPDF: {exc}", file=sys.stderr)

    # fallback：复用现有 PyMuPDF 按页提取逻辑，拼成一份纯文本
    from research_agent.core.ingest import extract_pages

    pages = extract_pages(file_path)
    return "\n\n".join(page.text for page in pages)


def parse_with_markitdown(file_path: Path) -> str:
    """MarkItDown 解析非 PDF 文件（DOCX/PPTX/XLSX/CSV/HTML/图片等）。"""
    from markitdown import MarkItDown

    converter = MarkItDown()
    result = converter.convert(str(file_path))
    return result.text_content


def parse_file(file_path: Path) -> str:
    """根据文件后缀选择解析器，返回 Markdown 文本。"""
    if not file_path.exists():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf_with_docling(file_path)
    elif suffix in SUPPORTED_MARKITDOWN_SUFFIXES:
        return parse_with_markitdown(file_path)
    elif suffix in (".md", ".txt"):
        return file_path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
