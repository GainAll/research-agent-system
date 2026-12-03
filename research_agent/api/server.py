"""
server -- FastAPI 服务层（Agent Harness）

职责：HTTP 端点定义、请求校验、Agent 运行生命周期管理。
设计意图：
  API 层是 Agent 的运行容器（Harness）。它管理 thread 生命周期，
  把 LangGraph 的 interrupt 暂停转成 HTTP 响应，把前端的 resume 请求转成 Command。
  Agent 逻辑和运行环境是分开的——换成 WebSocket 或消息队列也只改这里。

  Phase 2 新增：
  - POST /runs 改为异步——后台线程执行，立即返回 thread_id + "thinking"
  - current_node 实时追踪：GET /runs/{id} 在 thinking 状态下返回当前节点名
  - GET /knowledge/collections：列出所有知识库
  - GET /knowledge/{collection}/documents：文档列表 + chunk 统计
  - DELETE /knowledge/{collection}/documents/{source}：删除指定文档
  - POST /ingest 读取 manifest.json 注入 arxiv_url metadata
  - POST /export/pdf：Markdown → PDF 导出到 outputs/
  - GET /exports, GET /exports/{filename}：导出文件管理
  - GET /files/{filename}：论文 PDF 下载

学习要点：
  - Harness 模式：API 不参与 Agent 决策，只负责输入输出转换和生命周期管理
  - 异步执行 + 轮询：POST /runs 立即返回，前端 2s 轮询 GET /runs/{id}
  - 系统错误直接用 500 暴露，不伪装成 review 失败——错误传播链设计
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import urllib.parse
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import chromadb
import requests
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field

from research_agent.agents.graph import (
    ACTIVE_NODES,
    build_graph,
    build_thread_config,
    get_interrupt_payload,
    resume_human_review,
    run_agent,
)
from research_agent.core.ingest import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DENSITY_SCORE,
    DEFAULT_MODEL_PATH,
    TextChunk,
    build_chunks,
    build_chunks_from_markdown,
    deduplicate_against_collection,
    embed_chunks,
    load_embedding_model,
    score_chunk_density_batch,
    write_chunks_to_chroma,
)
from research_agent.core.distillation import get_relevant_summaries
from research_agent.core.experiment_registry import (
    DEFAULT_EXPERIMENTS_DIR,
    get_experiment,
    list_experiments,
)
from research_agent.core.llm_client import generate_chat_completion
from research_agent.core.parsers import parse_file
from research_agent.core.query import DEFAULT_HYBRID_ALPHA, DEFAULT_TOP_K, hybrid_search
from research_agent.core.run_registry import RunRegistry
from research_agent.core.skills import list_skills, run_skill
from research_agent.core.web_scraper import scrape_url


api = FastAPI(title="Research Agent API", version="1.0")
app = api

api.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

AGENT_STATE_DIR = Path(".agent_state")
AGENT_STATE_DIR.mkdir(parents=True, exist_ok=True)

# checkpointer 落盘到本地 sqlite——进程重启后 LangGraph 的完整 Agent State
# （检索结果/答案/引用/审查记录）依然可以通过 thread_id 读回来
_CHECKPOINT_CONN = sqlite3.connect(
    str(AGENT_STATE_DIR / "checkpoints.sqlite"), check_same_thread=False
)
_CHECKPOINTER = SqliteSaver(_CHECKPOINT_CONN)
_CHECKPOINTER.setup()

GRAPH = build_graph(checkpointer=_CHECKPOINTER)

# 任务"目录"：thread_id → 标题/模式/状态，落盘到本地 sqlite，重启后仍可查
# （RUN_STATES/RUN_PROGRESS 是进程内缓存，仅用于减少重复查询 checkpoint；
#  重启后这两个 dict 为空也没关系，状态会从 RUN_REGISTRY + checkpoint 重新读出）
RUN_REGISTRY = RunRegistry(AGENT_STATE_DIR / "runs_registry.sqlite")
RUN_REGISTRY.mark_interrupted_thinking_runs()
RUN_STATES: dict[str, dict[str, Any]] = {}

# 异步执行状态：thread_id → {"status": ..., "error": ...}
# status: "thinking" | "completed" | "human_review_required" | "error"
RUN_PROGRESS: dict[str, dict[str, Any]] = {}
RUN_CANCELLATIONS: set[str] = set()

# D2 多轮对话记忆：进程内存储，不落盘——conversation_id → [{question, answer}, ...]，
# 重启后历史会清空，符合"追问上下文"这种短期记忆的实际需求，不需要像 RUN_REGISTRY 那样持久化
CONVERSATIONS: dict[str, list[dict[str, str]]] = {}
THREAD_CONVERSATION_ID: dict[str, str] = {}

PAPERS_DIR = Path("papers")
OUTPUTS_DIR = Path("outputs")
MANIFEST_PATH = PAPERS_DIR / "manifest.json"

_EMBEDDING_MODEL = None


MODULE_DISPOSITIONS: list[dict[str, str]] = [
    {
        "module_name": "Survey mode",
        "disposition": "keep",
        "reason": "Current MVP and primary research workflow.",
    },
    {
        "module_name": "Paper upload / ingestion",
        "disposition": "keep",
        "reason": "Manual fallback and supplement for trusted automatic discovery.",
    },
    {
        "module_name": "Knowledge base document list",
        "disposition": "keep",
        "reason": "Shows what evidence the Survey workflow can use.",
    },
    {
        "module_name": "Grounded Q&A",
        "disposition": "keep",
        "reason": "Supporting workflow for inspecting evidence.",
    },
    {
        "module_name": "Knowledge map",
        "disposition": "remove",
        "reason": "Not material to the Survey MVP.",
    },
    {
        "module_name": "Code experiment lab",
        "disposition": "defer",
        "reason": "Future core module, not part of the current Survey MVP.",
    },
    {
        "module_name": "Skill writing assistant",
        "disposition": "hide",
        "reason": "Future writing phase, broader than the Survey MVP.",
    },
    {
        "module_name": "Health dashboard",
        "disposition": "hide",
        "reason": "Diagnostic surface, not a core research task.",
    },
    {
        "module_name": "Comparison analysis",
        "disposition": "experimental",
        "reason": "Potentially useful after the core Survey flow is validated.",
    },
]

SURVEY_PROMPT_PRESETS: list[dict[str, Any]] = [
    {
        "preset_id": "field_survey",
        "name": "领域调研报告",
        "description": "围绕一个研究方向梳理经典工作、里程碑、当前趋势和未来机会。",
        "required_sections": [
            "研究概览",
            "经典与里程碑论文",
            "主要技术路线",
            "当前趋势",
            "挑战与未来研究机会",
            "参考来源",
        ],
        "provenance": "original",
        "source_url": "",
        "license_note": "Original project-authored prompt preset; no external prompt license applies.",
    }
]

TRUSTED_PAPER_SOURCES: dict[str, dict[str, Any]] = {
    "arxiv": {
        "allowed_hosts": {"arxiv.org", "export.arxiv.org"},
        "allowed_extensions": {".pdf"},
        "allowed_content_types": {"application/pdf", "application/octet-stream"},
    },
    "semantic_scholar": {
        # Semantic Scholar openAccessPdf often points to publisher/preprint hosts.
        # Keep this allowlist deliberately small for the MVP; manual upload remains
        # available when a legitimate paper host is not yet listed.
        "allowed_hosts": {
            "arxiv.org",
            "export.arxiv.org",
            "openreview.net",
            "proceedings.mlr.press",
            "papers.nips.cc",
            "papers.neurips.cc",
            "openaccess.thecvf.com",
            "aclanthology.org",
        },
        "allowed_extensions": {".pdf"},
        "allowed_content_types": {"application/pdf", "application/octet-stream"},
    },
    "openalex": {
        # spec-005：OpenAlex oa_url 指向多种主机。constitution 要求只从可信学术源下载。
        # 扩到知名 CS 开放获取仓库（arxiv + openreview + PMLR + NeurIPS + CVF + ACL），
        # 让这些仓库托管的 OA 论文能下 PDF 全文；其余主机（出版商站点、doi.org 等）走摘要入库。
        "allowed_hosts": {
            "arxiv.org", "export.arxiv.org",
            "openreview.net",
            "proceedings.mlr.press",
            "papers.nips.cc", "papers.neurips.cc",
            "openaccess.thecvf.com",
            "aclanthology.org",
        },
        "allowed_extensions": {".pdf"},
        "allowed_content_types": {"application/pdf", "application/octet-stream"},
    },
}


@dataclass(frozen=True)
class DownloadValidationResult:
    allowed: bool
    status: str = ""
    reason: str = ""
    content: bytes | None = None


def get_embedding_model():
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = load_embedding_model(DEFAULT_MODEL_PATH)
    return _EMBEDDING_MODEL


def _load_manifest() -> dict[str, dict[str, str]]:
    """读取 papers/manifest.json（下载脚本和入库脚本之间的数据契约）。"""
    if not MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_manifest(manifest: dict[str, dict[str, Any]]) -> None:
    """把 /search/download 新下载的论文写回 manifest.json，供后续 /ingest 命中。"""
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _sanitize_filename(title: str, paper_id: str) -> str:
    """从标题生成安全文件名（与 scripts/fetch_papers.py 的命名规则保持一致）。"""
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)
    safe = "_".join(safe.split())[:80]
    return f"{paper_id.replace('/', '_')}_{safe}.pdf"


def _source_policy(source: str) -> dict[str, Any] | None:
    return TRUSTED_PAPER_SOURCES.get(source.strip().lower())


def _normalized_host(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    return (parsed.hostname or "").lower()


def validate_paper_download_candidate(paper: "PaperResultPayload") -> DownloadValidationResult:
    """下载前的边界校验：只允许可信论文源和 PDF 路径进入自动下载。

    这里拦的是"写入 papers/ 之前"的风险：任意 URL、可执行文件、非 HTTPS 等都
    不应该先落盘再解析。合法但未列入白名单的论文仍可通过手动上传补充。
    """
    if not paper.pdf_url:
        return DownloadValidationResult(False, "skipped", "No PDF URL available.")

    parsed = urllib.parse.urlparse(paper.pdf_url)
    if parsed.scheme != "https":
        return DownloadValidationResult(
            False, "unsafe_download_rejected", "Only HTTPS paper downloads are trusted."
        )

    policy = _source_policy(paper.source)
    if not policy:
        return DownloadValidationResult(
            False, "unsafe_download_rejected", f"Untrusted paper source: {paper.source or 'unknown'}."
        )

    host = _normalized_host(paper.pdf_url)
    if host not in policy["allowed_hosts"]:
        return DownloadValidationResult(
            False, "unsafe_download_rejected", f"Untrusted paper host: {host or 'unknown'}."
        )

    suffix = Path(parsed.path).suffix.lower()
    if suffix not in policy["allowed_extensions"]:
        # 无 .pdf 后缀但路径表明是 PDF 端点：arxiv /pdf/<id>、openreview /pdf?id=<id>。
        # Path.suffix 会取到 .09382v1 这种伪后缀而误拒。路径以 /pdf 结尾或含 /pdf/ 且后缀为
        # arxiv id 形态（含数字或为空）时放行，由 download_trusted_pdf_bytes 的 content-type +
        # %PDF- 魔数兜底。仍拒绝 .exe/.html 等真正的非 PDF 后缀。
        path_is_pdf_endpoint = parsed.path.rstrip("/").endswith("/pdf") or "/pdf/" in parsed.path
        pdf_endpoint_no_real_ext = path_is_pdf_endpoint and (not suffix or any(c.isdigit() for c in suffix))
        if not pdf_endpoint_no_real_ext:
            return DownloadValidationResult(
                False, "unsafe_download_rejected", f"Unsupported paper file type: {suffix or 'none'}."
            )

    return DownloadValidationResult(True)


def download_trusted_pdf_bytes(paper: "PaperResultPayload") -> DownloadValidationResult:
    """下载并校验 PDF 内容；成功前不写入磁盘。"""
    candidate = validate_paper_download_candidate(paper)
    if not candidate.allowed:
        return candidate

    assert paper.pdf_url is not None
    policy = _source_policy(paper.source) or {}
    try:
        response = requests.get(
            paper.pdf_url,
            headers={"User-Agent": "research-agent-system/1.0"},
            timeout=60,
        )
        response.raise_for_status()
    except Exception as exc:
        return DownloadValidationResult(False, "download_failed", str(exc))

    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    allowed_types = policy.get("allowed_content_types", set())
    if content_type and content_type not in allowed_types:
        return DownloadValidationResult(
            False, "unsafe_download_rejected", f"Unexpected content type: {content_type}."
        )

    content = response.content
    if not content.startswith(b"%PDF-"):
        return DownloadValidationResult(False, "unsafe_download_rejected", "Downloaded content is not a PDF.")

    return DownloadValidationResult(True, content=content)


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------

class RunRequest(BaseModel):
    question: str = Field(min_length=1)
    persist_dir: str = ".chroma"
    collection_name: str = DEFAULT_COLLECTION_NAME
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    max_revisions: int = Field(default=2, ge=0, le=10)
    mode: Literal["qa", "survey"] = "qa"
    # D2：同一个 conversation_id 的多轮提问会把之前的 Q&A 作为对话历史注入 prompt
    conversation_id: str | None = None
    # D1：混合检索里向量检索的权重占比，(1-alpha) 是 BM25 的权重，前端滑块可调
    alpha: float = Field(default=DEFAULT_HYBRID_ALPHA, ge=0.0, le=1.0)
    # Survey MVP：选择可复用调研 prompt preset；qa 模式忽略该字段
    preset_id: str | None = None


class ResumeRequest(BaseModel):
    human_decision: Literal["accept", "revise"]
    human_feedback: str = ""


class ExportPdfRequest(BaseModel):
    content: str = Field(min_length=1)
    title: str = "survey"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: Literal["frontier", "corpus_3y"] = "frontier"
    limit: int = Field(default=15, ge=1, le=50)


class PaperResultPayload(BaseModel):
    """前端选中要下载的论文——字段对齐 search.models.PaperResult。"""

    title: str
    authors: list[str] = []
    year: int = 0
    abstract: str = ""
    citation_count: int = 0
    source: str = ""
    paper_id: str = ""
    pdf_url: str | None = None
    arxiv_id: str | None = None
    mode: str = ""
    venue: str = ""
    is_oa: bool = False
    venue_type: str = ""


class SearchDownloadRequest(BaseModel):
    papers: list[PaperResultPayload] = Field(min_length=1)
    persist_dir: str = ".chroma"
    collection_name: str = DEFAULT_COLLECTION_NAME
    enable_density_scoring: bool = False


class CitationExpandRequest(BaseModel):
    arxiv_ids: list[str] = Field(min_length=1)
    limit_per_direction: int = Field(default=10, ge=1, le=50)


class SkillRunRequest(BaseModel):
    inputs: dict[str, str] = Field(default_factory=dict)


class PaperDraftRequest(BaseModel):
    section: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    persist_dir: str = ".chroma"
    collection_name: str = DEFAULT_COLLECTION_NAME
    experiment_summary: str = ""
    top_k: int = Field(default=8, ge=1, le=20)


class CompareRequest(BaseModel):
    # 2-5 个对比对象——少于 2 个没有对比的意义，超过 5 个表格会膨胀到不可读
    entities: list[str] = Field(min_length=2, max_length=5)
    persist_dir: str = ".chroma"
    collection_name: str = DEFAULT_COLLECTION_NAME
    top_k_per_entity: int = Field(default=5, ge=1, le=20)


class IngestUrlRequest(BaseModel):
    url: str = Field(min_length=1)
    persist_dir: str = ".chroma"
    collection_name: str = DEFAULT_COLLECTION_NAME
    enable_density_scoring: bool = False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def interrupt_payload_from_snapshot(thread_id: str) -> dict[str, Any] | None:
    snapshot = GRAPH.get_state(build_thread_config(thread_id))
    if not snapshot.interrupts:
        return get_interrupt_payload(RUN_STATES.get(thread_id, {}))
    return snapshot.interrupts[0].value


def latest_state_values(thread_id: str) -> dict[str, Any]:
    snapshot = GRAPH.get_state(build_thread_config(thread_id))
    values = dict(snapshot.values)
    if values:
        return values
    return {
        key: value
        for key, value in RUN_STATES.get(thread_id, {}).items()
        if key != "__interrupt__"
    }


def build_run_response(thread_id: str, state: dict[str, Any]) -> dict[str, Any]:
    """把 LangGraph State 转成 API 响应。"""
    payload = get_interrupt_payload(state) or interrupt_payload_from_snapshot(thread_id)
    values = latest_state_values(thread_id)

    if payload is not None:
        return {
            "thread_id": thread_id,
            "status": "human_review_required",
            "current_node": "human_review",
            "human_review": payload,
            "state": values,
            "conversation_id": THREAD_CONVERSATION_ID.get(thread_id),
        }

    return {
        "thread_id": thread_id,
        "status": "completed",
        "current_node": "",
        "conversation_id": THREAD_CONVERSATION_ID.get(thread_id),
        "answer": values.get("answer", ""),
        "citations": values.get("citations", []),
        "review": {
            "review_passed": values.get("review_passed"),
            "citation_validation_passed": values.get("citation_validation_passed"),
            "external_review_passed": values.get("external_review_passed"),
            "review_feedback": values.get("review_feedback", ""),
            "citation_validation_feedback": values.get("citation_validation_feedback", ""),
            "external_review_feedback": values.get("external_review_feedback", ""),
            "revision_count": values.get("revision_count", 0),
            "max_revisions": values.get("max_revisions", 2),
        },
        "node_trace": values.get("node_trace", []),
        "state": values,
    }


def ensure_known_thread(thread_id: str) -> None:
    if not RUN_REGISTRY.exists(thread_id):
        raise HTTPException(status_code=404, detail="run not found")


# ---------------------------------------------------------------------------
# 异步执行——后台线程跑 Agent，前端轮询 GET /runs/{id}
# ---------------------------------------------------------------------------

def _record_conversation_turn(thread_id: str, status: str, state: dict[str, Any]) -> None:
    """D2：run 真正 completed（不是还在等人工审核）时才把这轮 Q&A 记进对话历史——
    人工审核阶段答案可能还会被打回修订，没有定论的草稿不该污染后续追问的上下文。"""
    if status != "completed":
        return
    conversation_id = THREAD_CONVERSATION_ID.get(thread_id)
    if not conversation_id:
        return
    CONVERSATIONS.setdefault(conversation_id, []).append({
        "question": state.get("question", ""),
        "answer": state.get("answer", ""),
    })


def _run_agent_background(thread_id: str, request: RunRequest) -> None:
    """后台线程执行 Agent run。完成后更新 RUN_PROGRESS 和持久化的 RUN_REGISTRY。"""
    try:
        history = CONVERSATIONS.get(request.conversation_id, []) if request.conversation_id else []
        state = run_agent(
            question=request.question,
            persist_dir=Path(request.persist_dir),
            collection_name=request.collection_name,
            top_k=request.top_k,
            max_revisions=request.max_revisions,
            thread_id=thread_id,
            app=GRAPH,
            mode=request.mode,
            conversation_history=history,
            alpha=request.alpha,
            preset_id=request.preset_id,
        )
        if thread_id in RUN_CANCELLATIONS:
            return
        RUN_STATES[thread_id] = dict(state)
        payload = get_interrupt_payload(state)
        status = "human_review_required" if payload is not None else "completed"
        RUN_PROGRESS[thread_id] = {"status": status}
        RUN_REGISTRY.update_status(thread_id, status)
        _record_conversation_turn(thread_id, status, state)
    except Exception as exc:
        if thread_id in RUN_CANCELLATIONS:
            return
        RUN_PROGRESS[thread_id] = {"status": "error", "error": str(exc)}
        RUN_REGISTRY.update_status(thread_id, "error", error=str(exc))


def _resume_agent_background(
    thread_id: str, human_decision: str, human_feedback: str
) -> None:
    """后台线程执行 resume。"""
    try:
        state = resume_human_review(
            app=GRAPH,
            thread_id=thread_id,
            human_decision=human_decision,
            human_feedback=human_feedback,
        )
        if thread_id in RUN_CANCELLATIONS:
            return
        RUN_STATES[thread_id] = dict(state)
        payload = get_interrupt_payload(state)
        status = "human_review_required" if payload is not None else "completed"
        RUN_PROGRESS[thread_id] = {"status": status}
        RUN_REGISTRY.update_status(thread_id, status)
        _record_conversation_turn(thread_id, status, state)
    except Exception as exc:
        if thread_id in RUN_CANCELLATIONS:
            return
        RUN_PROGRESS[thread_id] = {"status": "error", "error": str(exc)}
        RUN_REGISTRY.update_status(thread_id, "error", error=str(exc))


# ---------------------------------------------------------------------------
# Endpoints: health
# ---------------------------------------------------------------------------

@api.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Endpoints: search（多源论文搜索 + 批量下载入库）
# ---------------------------------------------------------------------------

@api.post("/search")
def search_papers_endpoint(request: SearchRequest) -> dict[str, Any]:
    """按领域关键词搜索论文（OpenAlex），只返回候选列表，不下载。失败返回 502 SEARCH_FAILED。"""
    from research_agent.search.search_engine import search_papers

    try:
        results = search_papers(request.query, mode=request.mode, limit=request.limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"SEARCH_FAILED: {exc}") from exc

    return {"results": [asdict(paper) for paper in results]}


@api.get("/modules/dispositions")
def get_module_dispositions() -> dict[str, Any]:
    """返回当前 Spec Kit Survey MVP 对已有模块的产品取舍。"""
    return {"modules": MODULE_DISPOSITIONS}


@api.get("/survey/presets")
def list_survey_presets() -> dict[str, Any]:
    """列出可复用 Survey prompt preset。"""
    return {"presets": SURVEY_PROMPT_PRESETS}


@api.post("/search/download")
def download_and_ingest_papers(request: SearchDownloadRequest) -> dict[str, Any]:
    """批量下载所选论文 PDF 到 papers/，更新 manifest，并直接入库 ChromaDB。"""
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()
    persist_path = Path(request.persist_dir)
    model = get_embedding_model()

    results: list[dict[str, Any]] = []
    for paper in request.papers:
        file_id = paper.arxiv_id or paper.paper_id or str(uuid4())
        arxiv_url = f"https://arxiv.org/abs/{paper.arxiv_id}" if paper.arxiv_id else ""
        # 溯源元数据（manifest + ChromaDB 共用）。paper_category 键保留向后兼容，存 mode 值
        provenance = {
            "arxiv_id": paper.arxiv_id or "",
            "arxiv_url": arxiv_url,
            "title": paper.title,
            "source": paper.source,
            "origin": "auto_discovered",
            "trusted_source_id": paper.source,
            "pdf_url": paper.pdf_url or "",
            "mode": paper.mode or "uncategorized",
            "venue": paper.venue or "",
            "is_oa": paper.is_oa,
            "citation_count": paper.citation_count,
            "year": paper.year,
        }
        chunk_meta = {
            "arxiv_url": arxiv_url,
            "origin": "auto_discovered",
            "trusted_source_id": paper.source,
            "paper_category": paper.mode or "uncategorized",
            "paper_title": paper.title,
            "pdf_url": paper.pdf_url or "",
            "year": paper.year,
            "citation_count": paper.citation_count,
            "venue": paper.venue or "",
            "is_oa": paper.is_oa,
        }

        # spec-005：优先可信主机 PDF 下载；不可信主机/非 OA 走摘要兜底（不丢弃）
        via = "abstract"
        filename: str | None = None
        chunks: list[TextChunk] = []
        if paper.pdf_url:
            downloaded = download_trusted_pdf_bytes(paper)
            if downloaded.allowed:
                filename = _sanitize_filename(paper.title, file_id)
                output_path = PAPERS_DIR / filename
                output_path.write_bytes(downloaded.content or b"")
                try:
                    _, built = build_chunks(output_path)
                    chunks = [
                        TextChunk(
                            chunk_id=c.chunk_id, source=filename, page_number=c.page_number,
                            text=c.text, section=c.section,
                        )
                        for c in built
                    ]
                    via = "pdf"
                except Exception as exc:
                    results.append({"title": paper.title, "status": "ingest_failed", "filename": filename, "reason": str(exc)})
                    continue
            # downloaded 未通过校验 -> via 仍为 abstract，走摘要兜底

        if via == "abstract":
            # 无可信 PDF：优先摘要入库。OpenAlex 很多非 OA 论文没有摘要（abstract_inverted_index
            # 为空），此时用最小元数据（标题+期刊+年份+作者+引用）入库，保证论文在库中可被综述引用
            # （内容深度有限，综述需诚实标注）。只有连标题都没有才跳过。
            if paper.abstract:
                text = f"{paper.title}\n\n{paper.abstract}"
                section = "abstract"
            else:
                parts = [paper.title]
                if paper.venue:
                    parts.append(f"venue: {paper.venue}")
                if paper.year:
                    parts.append(f"year: {paper.year}")
                if paper.authors:
                    parts.append(f"authors: {', '.join(paper.authors[:5])}")
                if paper.citation_count:
                    parts.append(f"citations: {paper.citation_count}")
                text = "\n".join(parts)
                section = "metadata"
                via = "metadata"
                if len(text.strip()) < 15:
                    results.append({"title": paper.title, "status": "skipped", "reason": "No PDF, no abstract, no usable metadata."})
                    continue
            filename = f"openalex_{file_id}_{via}.txt"
            chunks = [
                TextChunk(
                    chunk_id=f"{file_id}_{via}", source=filename, page_number=1,
                    text=text, section=section,
                )
            ]

        manifest[filename] = provenance
        try:
            embeddings = embed_chunks(chunks=chunks, model=model)
            written, skipped_duplicates = _dedup_score_and_write(
                chunks=chunks,
                embeddings=embeddings,
                persist_dir=persist_path,
                collection_name=request.collection_name,
                extra_metadata=chunk_meta,
                enable_density_scoring=request.enable_density_scoring,
            )
            results.append({
                "title": paper.title,
                "status": "ingested",
                "via": via,
                "filename": filename,
                "chunks": written,
                "skipped_duplicates": skipped_duplicates,
            })
        except Exception as exc:
            results.append({"title": paper.title, "status": "ingest_failed", "filename": filename, "reason": str(exc)})

    _save_manifest(manifest)
    return {"results": results}


@api.post("/search/expand")
def expand_citations(request: CitationExpandRequest) -> dict[str, Any]:
    """从种子论文（按 arXiv ID）沿引文链扩展候选论文，排除 manifest 里已下载过的。"""
    from research_agent.search.citation_expansion import expand_from_seeds

    manifest = _load_manifest()
    existing_arxiv_ids = {v.get("arxiv_id") for v in manifest.values() if v.get("arxiv_id")}

    try:
        results = expand_from_seeds(
            request.arxiv_ids,
            limit_per_direction=request.limit_per_direction,
            exclude_arxiv_ids=existing_arxiv_ids,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Citation expansion failed: {exc}") from exc

    return {"results": [asdict(paper) for paper in results]}


def _dedup_score_and_write(
    chunks: list[TextChunk],
    embeddings: list[list[float]],
    persist_dir: Path,
    collection_name: str,
    extra_metadata: dict[str, Any] | None = None,
    enable_density_scoring: bool = False,
) -> tuple[int, int]:
    """C1 语义去重 + C2 信息密度打分（可选），再写入 ChromaDB。返回 (写入数, 去重跳过数)。

    三个入库端点（/ingest, /ingest/url, /search/download）都要走这一段，
    抽成共享函数避免三处重复维护同样的去重/打分/写库顺序。

    密度打分默认关闭——它是逐批调 LLM 打分，入库几十篇论文就是几十次额外的 LLM
    调用，明显拖慢入库速度、消耗额度，而且很多场景根本不需要这个信号（比如只是
    临时建一个小知识库测试）。需要这个信号时（比如要喂给 distillation 做精细化
    摘要）显式传 enable_density_scoring=True 再付这个成本。
    """
    original_count = len(chunks)
    chunks, embeddings = deduplicate_against_collection(
        chunks, embeddings, persist_dir=persist_dir, collection_name=collection_name
    )
    skipped = original_count - len(chunks)
    if not chunks:
        return 0, skipped

    if enable_density_scoring:
        density_scores = score_chunk_density_batch(chunks)
    else:
        density_scores = [DEFAULT_DENSITY_SCORE] * len(chunks)
    per_chunk_metadata = [{"density_score": s} for s in density_scores]

    written = write_chunks_to_chroma(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=persist_dir,
        collection_name=collection_name,
        extra_metadata=extra_metadata,
        per_chunk_metadata=per_chunk_metadata,
    )
    return written, skipped


# ---------------------------------------------------------------------------
# Endpoints: ingest（读取 manifest 注入 arxiv_url）
# ---------------------------------------------------------------------------

@api.post("/ingest")
async def ingest_pdf(
    file: UploadFile,
    persist_dir: str = ".chroma",
    collection_name: str = DEFAULT_COLLECTION_NAME,
    enable_density_scoring: bool = False,
) -> dict[str, Any]:
    """接收上传的文件（PDF/DOCX/PPTX/XLSX/CSV/HTML/图片/MD/TXT），解析 → embedding → 入库 ChromaDB。"""
    if not file.filename:
        raise HTTPException(status_code=422, detail="File must have a filename.")

    suffix = Path(file.filename).suffix.lower()
    content = await file.read()
    if len(content) < 100:
        raise HTTPException(status_code=422, detail="File is too small to be valid.")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(content)
        tmp.flush()
        tmp_path = Path(tmp.name)

        try:
            if suffix == ".pdf":
                pages, chunks = build_chunks(tmp_path)
            else:
                # 非 PDF 没有天然的"页"概念，统一走 Markdown 切块路径
                markdown_text = parse_file(tmp_path)
                chunks = build_chunks_from_markdown(markdown_text, source=file.filename)
                pages = []
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"File parsing failed: {exc}") from exc

    if not chunks:
        return {
            "filename": file.filename,
            "pages": len(pages),
            "chunks": 0,
            "message": "No text could be extracted from this file.",
        }

    # 查 manifest 获取 arxiv_url——下载脚本和入库脚本之间的数据契约
    manifest = _load_manifest()
    manifest_entry = manifest.get(file.filename, {})
    arxiv_url = manifest_entry.get("arxiv_url", "")

    chunks = [
        TextChunk(
            chunk_id=chunk.chunk_id,
            source=file.filename,
            page_number=chunk.page_number,
            text=chunk.text,
            section=chunk.section,
        )
        for chunk in chunks
    ]

    model = get_embedding_model()
    embeddings = embed_chunks(chunks=chunks, model=model)
    written, skipped_duplicates = _dedup_score_and_write(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=Path(persist_dir),
        collection_name=collection_name,
        extra_metadata={
            "arxiv_url": arxiv_url,
            "origin": manifest_entry.get("origin", "manual_upload"),
            "trusted_source_id": manifest_entry.get("trusted_source_id", ""),
            "paper_category": manifest_entry.get("category", "uncategorized"),
            "paper_title": manifest_entry.get("title", file.filename),
            "pdf_url": manifest_entry.get("pdf_url", ""),
            "year": manifest_entry.get("year", 0),
            "citation_count": manifest_entry.get("citation_count", 0),
        },
        enable_density_scoring=enable_density_scoring,
    )

    return {
        "filename": file.filename,
        "pages": len(pages),
        "chunks": written,
        "skipped_duplicates": skipped_duplicates,
        "arxiv_url": arxiv_url,
        "message": f"Successfully ingested {written} chunks from {len(pages)} pages.",
    }


@api.post("/ingest/url")
def ingest_url(request: IngestUrlRequest) -> dict[str, Any]:
    """抓取 URL 正文 → Markdown → chunk → embed → 入库。"""
    try:
        scraped = scrape_url(request.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to scrape URL: {exc}") from exc

    chunks = build_chunks_from_markdown(
        markdown_text=scraped["content_markdown"],
        source=request.url,
    )
    if not chunks:
        return {
            "url": request.url,
            "title": scraped["title"],
            "chunks_count": 0,
            "message": "No text could be extracted from this URL.",
        }

    model = get_embedding_model()
    embeddings = embed_chunks(chunks=chunks, model=model)
    written, skipped_duplicates = _dedup_score_and_write(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=Path(request.persist_dir),
        collection_name=request.collection_name,
        extra_metadata={
            "url": request.url,
            "title": scraped["title"],
            "author": scraped["author"] or "",
            "date": scraped["date"] or "",
        },
        enable_density_scoring=request.enable_density_scoring,
    )

    return {
        "url": request.url,
        "title": scraped["title"],
        "chunks_count": written,
        "skipped_duplicates": skipped_duplicates,
        "message": f"Successfully ingested {written} chunks from {request.url}.",
    }


# ---------------------------------------------------------------------------
# Endpoints: knowledge（集合列表 + 文档管理 + 删除）
# ---------------------------------------------------------------------------

@api.get("/knowledge/persist-dirs")
def list_persist_dirs() -> dict[str, Any]:
    """扫描项目根目录，列出所有已建立的 ChromaDB 知识库目录。

    用 chroma.sqlite3 是否存在来判断"已建立"，而不是按目录名前缀匹配——
    这样用户自己起的目录名（不一定叫 .chroma_xxx）也能被前端下拉列表发现。
    """
    project_root = Path(".")
    persist_dirs = sorted(
        entry.name
        for entry in project_root.iterdir()
        if entry.is_dir() and (entry / "chroma.sqlite3").exists()
    )
    return {"persist_dirs": persist_dirs}


@api.get("/knowledge/collections")
def list_collections(persist_dir: str = ".chroma") -> dict[str, Any]:
    """列出所有 ChromaDB collection。"""
    persist_path = Path(persist_dir)
    if not persist_path.exists():
        return {"collections": []}
    try:
        client = chromadb.PersistentClient(path=str(persist_path))
        cols = client.list_collections()
        return {
            "collections": [
                {"name": col.name, "count": col.count()}
                for col in cols
            ]
        }
    except Exception:
        return {"collections": []}


@api.get("/knowledge/{collection_name}/documents")
def get_collection_documents(
    collection_name: str,
    persist_dir: str = ".chroma",
) -> dict[str, Any]:
    """返回指定知识库的文档列表和 chunk 统计。"""
    persist_path = Path(persist_dir)
    if not persist_path.exists():
        return {"total_chunks": 0, "documents": []}

    try:
        client = chromadb.PersistentClient(path=str(persist_path))
        collection = client.get_collection(name=collection_name)
    except Exception:
        return {"total_chunks": 0, "documents": []}

    total = collection.count()
    if total == 0:
        return {"total_chunks": 0, "documents": []}

    all_meta = collection.get(include=["metadatas"])
    metadatas = all_meta.get("metadatas", [])

    doc_stats: dict[str, dict[str, Any]] = {}
    for meta in metadatas:
        source = meta.get("source", "unknown")
        if source not in doc_stats:
            doc_stats[source] = {
                "source": source,
                "chunks": 0,
                "pages": set(),
                "arxiv_url": meta.get("arxiv_url", ""),
                "origin": meta.get("origin", ""),
                "trusted_source_id": meta.get("trusted_source_id", ""),
                "paper_category": meta.get("paper_category", ""),
                "paper_title": meta.get("paper_title", ""),
                "pdf_url": meta.get("pdf_url", ""),
                "year": meta.get("year", 0),
                "citation_count": meta.get("citation_count", 0),
            }
        doc_stats[source]["chunks"] += 1
        doc_stats[source]["pages"].add(meta.get("page_number", 0))

    documents = [
        {
            "source": info["source"],
            "chunks": info["chunks"],
            "pages": len(info["pages"]),
            "arxiv_url": info.get("arxiv_url", ""),
            "origin": info.get("origin", ""),
            "trusted_source_id": info.get("trusted_source_id", ""),
            "paper_category": info.get("paper_category", ""),
            "paper_title": info.get("paper_title", ""),
            "pdf_url": info.get("pdf_url", ""),
            "year": info.get("year", 0),
            "citation_count": info.get("citation_count", 0),
        }
        for info in sorted(doc_stats.values(), key=lambda x: x["source"])
    ]

    return {"total_chunks": total, "documents": documents}


@api.get("/knowledge/{collection_name}/stats")
def get_collection_stats(
    collection_name: str,
    persist_dir: str = ".chroma",
) -> dict[str, Any]:
    """聚合知识库质量指标：章节分布、密度分布、各文档平均密度。

    density_score/section 都是入库时写入 chunk metadata 的（C2/C3），这里只做
    一次性聚合统计——不重新跑 LLM，所以接口本身很轻，可以随时被前端轮询展示。
    """
    empty_stats = {
        "total_chunks": 0,
        "section_distribution": {},
        "density_distribution": {},
        "avg_density_per_doc": [],
    }

    persist_path = Path(persist_dir)
    if not persist_path.exists():
        return empty_stats

    try:
        client = chromadb.PersistentClient(path=str(persist_path))
        collection = client.get_collection(name=collection_name)
    except Exception:
        return empty_stats

    total = collection.count()
    if total == 0:
        return empty_stats

    all_meta = collection.get(include=["metadatas"])
    metadatas = all_meta.get("metadatas", [])

    section_counts: dict[str, int] = {}
    density_counts: dict[str, int] = {}
    doc_density_sum: dict[str, float] = {}
    doc_density_count: dict[str, int] = {}

    for meta in metadatas:
        section = meta.get("section") or "unknown"
        section_counts[section] = section_counts.get(section, 0) + 1

        density = meta.get("density_score")
        # density_score 用字符串做 key——JSON 对象的 key 本来就只能是字符串，
        # 不如入库时就统一成字符串，省去前端再转换
        density_key = str(density) if density is not None else "unknown"
        density_counts[density_key] = density_counts.get(density_key, 0) + 1

        if density is not None:
            source = meta.get("source", "unknown")
            doc_density_sum[source] = doc_density_sum.get(source, 0.0) + float(density)
            doc_density_count[source] = doc_density_count.get(source, 0) + 1

    avg_density_per_doc = [
        {
            "source": source,
            "avg_density": round(doc_density_sum[source] / doc_density_count[source], 2),
        }
        for source in sorted(doc_density_count)
    ]

    return {
        "total_chunks": total,
        "section_distribution": section_counts,
        "density_distribution": density_counts,
        "avg_density_per_doc": avg_density_per_doc,
    }


@api.get("/knowledge/{collection_name}/health")
def get_collection_health(
    collection_name: str,
    persist_dir: str = ".chroma",
) -> dict[str, Any]:
    """知识库健康仪表盘（C10）：规模/覆盖率/质量/新鲜度/冗余度五个维度 + 问题清单。

    五个维度都是从已有 chunk metadata + manifest.json 直接算出来的统计量，不引入
    新的打分模型——避免"健康度"本身又变成一个需要单独维护、可能跑偏的黑盒指标。
    """
    empty_health = {
        "size": {"total_chunks": 0, "total_documents": 0, "total_pages": 0, "avg_chunks_per_doc": 0.0},
        "coverage": {
            "section_distribution": {}, "section_tagged_ratio": 0.0,
            "documents_with_arxiv_url": 0, "documents_without_arxiv_url": 0,
        },
        "quality": {
            "avg_density": None, "density_distribution": {},
            "density_scored_ratio": 0.0, "low_density_ratio": 0.0,
        },
        "freshness": {"year_distribution": {}, "oldest_year": None, "newest_year": None},
        "redundancy": {"avg_chunks_per_page": 0.0, "max_chunks_per_page_doc": None},
        "problems": [],
    }

    persist_path = Path(persist_dir)
    if not persist_path.exists():
        return empty_health

    try:
        client = chromadb.PersistentClient(path=str(persist_path))
        collection = client.get_collection(name=collection_name)
    except Exception:
        return empty_health

    total_chunks = collection.count()
    if total_chunks == 0:
        return empty_health

    all_meta = collection.get(include=["metadatas"])
    metadatas = all_meta.get("metadatas", [])
    manifest = _load_manifest()

    section_counts: dict[str, int] = {}
    density_counts: dict[str, int] = {}
    doc_chunks: dict[str, int] = {}
    doc_pages: dict[str, set[int]] = {}
    doc_has_arxiv: dict[str, bool] = {}

    for meta in metadatas:
        source = meta.get("source", "unknown")
        doc_chunks[source] = doc_chunks.get(source, 0) + 1
        doc_pages.setdefault(source, set()).add(meta.get("page_number", 0))
        doc_has_arxiv[source] = doc_has_arxiv.get(source, False) or bool(meta.get("arxiv_url"))

        section = meta.get("section") or "unknown"
        section_counts[section] = section_counts.get(section, 0) + 1

        density = meta.get("density_score")
        density_key = str(density) if density is not None else "unknown"
        density_counts[density_key] = density_counts.get(density_key, 0) + 1

    total_documents = len(doc_chunks)
    total_pages = sum(len(pages) for pages in doc_pages.values())

    size = {
        "total_chunks": total_chunks,
        "total_documents": total_documents,
        "total_pages": total_pages,
        "avg_chunks_per_doc": round(total_chunks / total_documents, 1) if total_documents else 0.0,
    }

    section_tagged = total_chunks - section_counts.get("unknown", 0)
    documents_with_arxiv = sum(1 for v in doc_has_arxiv.values() if v)
    coverage = {
        "section_distribution": section_counts,
        "section_tagged_ratio": round(section_tagged / total_chunks, 3),
        "documents_with_arxiv_url": documents_with_arxiv,
        "documents_without_arxiv_url": total_documents - documents_with_arxiv,
    }

    scored_entries = [(int(k), v) for k, v in density_counts.items() if k != "unknown"]
    scored_chunk_count = sum(v for _, v in scored_entries)
    avg_density = (
        round(sum(score * count for score, count in scored_entries) / scored_chunk_count, 2)
        if scored_chunk_count else None
    )
    low_density_count = sum(count for score, count in scored_entries if score <= 2)
    quality = {
        "avg_density": avg_density,
        "density_distribution": density_counts,
        "density_scored_ratio": round(scored_chunk_count / total_chunks, 3),
        "low_density_ratio": round(low_density_count / scored_chunk_count, 3) if scored_chunk_count else 0.0,
    }

    # freshness：year 来自 manifest.json（搜索下载时记录），不是每篇论文都有——
    # 手动上传/网页抓取的文档天然没有这个字段，统计时直接跳过而不是当成 0 年
    year_counts: dict[str, int] = {}
    years: list[int] = []
    for source in doc_chunks:
        year = manifest.get(source, {}).get("year")
        if year:
            year_counts[str(year)] = year_counts.get(str(year), 0) + 1
            years.append(int(year))
    freshness = {
        "year_distribution": year_counts,
        "oldest_year": min(years) if years else None,
        "newest_year": max(years) if years else None,
    }

    # redundancy：chunk/page 比例异常高的文档，往往是切块切得太碎，证据片段重复度高
    chunks_per_page = {
        source: doc_chunks[source] / max(len(doc_pages[source]), 1) for source in doc_chunks
    }
    avg_chunks_per_page = round(sum(chunks_per_page.values()) / len(chunks_per_page), 2)
    max_source = max(chunks_per_page, key=lambda s: chunks_per_page[s])
    redundancy = {
        "avg_chunks_per_page": avg_chunks_per_page,
        "max_chunks_per_page_doc": {
            "source": max_source,
            "chunks_per_page": round(chunks_per_page[max_source], 2),
        },
    }

    # problems：把几个维度里偏离正常范围的情况列出来，阈值是经验值，不是严格统计检验
    problems: list[dict[str, str]] = []
    if coverage["section_tagged_ratio"] < 0.5:
        problems.append({
            "severity": "warning",
            "message": f"{round((1 - coverage['section_tagged_ratio']) * 100)}% 的文本块没有章节标注，可能是较早入库、未经过章节标注处理",
        })
    if quality["density_scored_ratio"] < 0.5:
        problems.append({
            "severity": "info",
            "message": f"{round((1 - quality['density_scored_ratio']) * 100)}% 的文本块没有密度评分，入库时未开启密度评分",
        })
    elif quality["low_density_ratio"] > 0.3:
        problems.append({
            "severity": "warning",
            "message": f"{round(quality['low_density_ratio'] * 100)}% 已打分文本块密度评分较低（≤2），知识库整体信息密度偏低",
        })
    if coverage["documents_without_arxiv_url"] > 0:
        problems.append({
            "severity": "info",
            "message": f"{coverage['documents_without_arxiv_url']} 篇文档缺少 arxiv_url，可能来自网页抓取或手动上传",
        })
    if avg_chunks_per_page > 5:
        problems.append({
            "severity": "warning",
            "message": f"平均每页 {avg_chunks_per_page} 个文本块，偏高，可能存在切块过细导致的冗余",
        })

    return {
        "size": size,
        "coverage": coverage,
        "quality": quality,
        "freshness": freshness,
        "redundancy": redundancy,
        "problems": problems,
    }


@api.delete("/knowledge/{collection_name}/documents/{source:path}")
def delete_document(
    collection_name: str,
    source: str,
    persist_dir: str = ".chroma",
) -> dict[str, Any]:
    """删除指定文档的所有 chunk。"""
    persist_path = Path(persist_dir)
    try:
        client = chromadb.PersistentClient(path=str(persist_path))
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Collection not found: {exc}") from exc

    # 找到该 source 的所有 chunk ID
    all_data = collection.get(include=["metadatas"])
    ids_to_delete = [
        doc_id
        for doc_id, meta in zip(all_data["ids"], all_data["metadatas"])
        if meta.get("source") == source
    ]

    if not ids_to_delete:
        raise HTTPException(status_code=404, detail=f"No chunks found for source: {source}")

    collection.delete(ids=ids_to_delete)
    return {"deleted_chunks": len(ids_to_delete), "source": source}


# 保留旧的 /knowledge 端点兼容前端
@api.get("/knowledge")
def get_knowledge(
    persist_dir: str = ".chroma",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict[str, Any]:
    """返回知识库的文档列表和 chunk 统计（兼容旧前端）。"""
    return get_collection_documents(
        collection_name=collection_name, persist_dir=persist_dir
    )


# ---------------------------------------------------------------------------
# Endpoints: runs（异步执行 + 实时节点追踪）
# ---------------------------------------------------------------------------

@api.post("/runs")
def create_run(request: RunRequest) -> dict[str, Any]:
    """启动 Agent run——后台线程异步执行，立即返回 thread_id。"""
    thread_id = str(uuid4())
    title = request.question.strip() or "Untitled run"
    RUN_REGISTRY.register(thread_id, title=title, mode=request.mode, status="thinking")
    RUN_PROGRESS[thread_id] = {"status": "thinking"}
    if request.conversation_id:
        THREAD_CONVERSATION_ID[thread_id] = request.conversation_id

    t = threading.Thread(
        target=_run_agent_background,
        args=(thread_id, request),
        daemon=True,
    )
    t.start()

    return {
        "thread_id": thread_id,
        "status": "thinking",
        "current_node": "",
        "conversation_id": request.conversation_id,
    }


@api.get("/runs")
def list_runs() -> dict[str, Any]:
    """列出所有历史任务（从持久化 registry 读取，进程重启后依然完整）。"""
    return {
        "runs": [
            {
                "thread_id": r.thread_id,
                "title": r.title,
                "mode": r.mode,
                "status": r.status,
                "error": r.error,
                "created_at": r.created_at,
                "updated_at": r.updated_at,
                # conversation_id 只在内存里（THREAD_CONVERSATION_ID 不落盘），重启后这里会是 None——
                # 前端据此把同一对话的多轮 run 分组展示，重启后退化成各自独立的单轮 run，可接受
                "conversation_id": THREAD_CONVERSATION_ID.get(r.thread_id),
            }
            for r in RUN_REGISTRY.list_all()
        ]
    }


@api.get("/runs/{thread_id}")
def get_run(thread_id: str) -> dict[str, Any]:
    """查询 run 最新状态。thinking 状态下返回 current_node 驱动流程图。"""
    ensure_known_thread(thread_id)
    progress = RUN_PROGRESS.get(thread_id)

    if progress is None:
        # 进程重启后内存缓存为空，从持久化 registry 重建状态
        record = RUN_REGISTRY.get(thread_id)
        progress = {"status": record.status if record else "completed", "error": record.error if record else None}

    status = progress.get("status", "completed")

    if status == "canceled":
        return {
            "thread_id": thread_id,
            "status": "canceled",
            "current_node": "",
            "error": progress.get("error") or "Run canceled by user.",
            "conversation_id": THREAD_CONVERSATION_ID.get(thread_id),
        }

    if status == "thinking":
        # 从 checkpoint 读取已完成节点的 trace
        try:
            snapshot = GRAPH.get_state(build_thread_config(thread_id))
            values = dict(snapshot.values) if snapshot.values else {}
        except Exception:
            values = {}

        return {
            "thread_id": thread_id,
            "status": "thinking",
            "current_node": ACTIVE_NODES.get(thread_id, ""),
            "node_trace": values.get("node_trace", []),
            "conversation_id": THREAD_CONVERSATION_ID.get(thread_id),
        }

    if status == "error":
        return {
            "thread_id": thread_id,
            "status": "error",
            "current_node": "",
            "error": progress.get("error") or "Unknown error",
            "conversation_id": THREAD_CONVERSATION_ID.get(thread_id),
        }

    # completed 或 human_review_required
    state = RUN_STATES.get(thread_id) or latest_state_values(thread_id)
    return build_run_response(thread_id=thread_id, state=state)


@api.post("/runs/{thread_id}/resume")
def resume_run(thread_id: str, request: ResumeRequest) -> dict[str, Any]:
    """恢复暂停在 human_review 的 run——也改为异步执行。"""
    ensure_known_thread(thread_id)

    if request.human_decision == "revise" and not request.human_feedback.strip():
        raise HTTPException(
            status_code=422,
            detail="human_feedback is required when human_decision is revise",
        )

    RUN_PROGRESS[thread_id] = {"status": "thinking"}
    RUN_REGISTRY.update_status(thread_id, "thinking")
    t = threading.Thread(
        target=_resume_agent_background,
        args=(thread_id, request.human_decision, request.human_feedback),
        daemon=True,
    )
    t.start()

    return {"thread_id": thread_id, "status": "thinking", "current_node": ""}


@api.post("/runs/{thread_id}/cancel")
def cancel_run(thread_id: str) -> dict[str, Any]:
    """Stop tracking a run and mark it canceled.

    Python cannot safely kill an already-running worker thread, especially if it
    is inside an LLM/network call. Cancellation is therefore cooperative: the UI
    stops polling immediately, the registry is marked canceled, and a late
    worker result is ignored.
    """
    ensure_known_thread(thread_id)
    RUN_CANCELLATIONS.add(thread_id)
    ACTIVE_NODES.pop(thread_id, None)
    RUN_PROGRESS[thread_id] = {
        "status": "canceled",
        "error": "Run canceled by user.",
    }
    RUN_REGISTRY.update_status(thread_id, "canceled", error="Run canceled by user.")
    return {
        "thread_id": thread_id,
        "status": "canceled",
        "current_node": "",
        "error": "Run canceled by user.",
        "conversation_id": THREAD_CONVERSATION_ID.get(thread_id),
    }


# ---------------------------------------------------------------------------
# Endpoints: PDF 导出
# ---------------------------------------------------------------------------

@api.post("/export/pdf")
def export_pdf(request: ExportPdfRequest) -> dict[str, Any]:
    """Markdown → PDF，保存到 outputs/ 目录。"""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import markdown
        from xhtml2pdf import pisa
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="PDF export requires 'markdown' and 'xhtml2pdf' packages.",
        ) from exc

    html_body = markdown.markdown(
        request.content, extensions=["tables", "fenced_code"]
    )
    # 中文 PDF 渲染需要指定 UTF-8 编码
    html_full = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
body {{ font-family: "Helvetica", "Arial", sans-serif; font-size: 12px; line-height: 1.6; margin: 40px; }}
h1 {{ font-size: 20px; margin-bottom: 10px; }}
h2 {{ font-size: 16px; margin-top: 20px; }}
h3 {{ font-size: 14px; }}
code {{ background: #f5f5f5; padding: 2px 4px; font-size: 11px; }}
pre {{ background: #f5f5f5; padding: 10px; font-size: 11px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; }}
th {{ background: #f0f0f0; }}
</style></head><body>{html_body}</body></html>"""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in request.title)[:50]
    filename = f"{safe_title}_{timestamp}.pdf"
    output_path = OUTPUTS_DIR / filename

    with open(output_path, "wb") as f:
        status = pisa.CreatePDF(html_full, dest=f, encoding="utf-8")

    if status.err:
        raise HTTPException(status_code=500, detail="PDF generation failed.")

    return {
        "filename": filename,
        "path": str(output_path),
        "download_url": f"/exports/{filename}",
    }


@api.get("/exports")
def list_exports() -> dict[str, Any]:
    """列出 outputs/ 目录下所有导出文件。"""
    if not OUTPUTS_DIR.exists():
        return {"exports": []}
    files = sorted(OUTPUTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {
        "exports": [
            {
                "filename": f.name,
                "size_bytes": f.stat().st_size,
                "download_url": f"/exports/{f.name}",
            }
            for f in files
        ]
    }


@api.get("/exports/{filename}")
def download_export(filename: str):
    """下载指定的导出文件。"""
    file_path = OUTPUTS_DIR / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Export file not found.")
    return FileResponse(file_path, media_type="application/pdf", filename=filename)


# ---------------------------------------------------------------------------
# Endpoints: 已有本地实验记录（公开版本不执行代码）
# ---------------------------------------------------------------------------

@api.get("/experiments")
def list_experiments_endpoint() -> dict[str, Any]:
    """列出所有历史实验（按时间倒序），用于前端做结果对比表格。"""
    return {"experiments": list_experiments()}


@api.get("/experiments/{experiment_id}")
def get_experiment_endpoint(experiment_id: str) -> dict[str, Any]:
    record = get_experiment(experiment_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return record


@api.get("/experiments/{experiment_id}/artifacts/{filename}")
def get_experiment_artifact(experiment_id: str, filename: str):
    """下载/预览某次实验产生的文件（图片、result.json 等）。"""
    file_path = DEFAULT_EXPERIMENTS_DIR / experiment_id / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(file_path)


# ---------------------------------------------------------------------------
# Endpoints: Skill 系统（E5）+ 论文写作助手（E6）
# ---------------------------------------------------------------------------

@api.get("/skills")
def list_skills_endpoint() -> dict[str, Any]:
    """列出 skills/ 目录下所有可用 Skill 模板及其输入字段。"""
    return {"skills": list_skills()}


@api.post("/skills/{name}/run")
def run_skill_endpoint(name: str, request: SkillRunRequest) -> dict[str, Any]:
    """通用 Skill 执行：前端直接提供模板需要的全部输入字段。"""
    try:
        output = run_skill(name, request.inputs)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"output": output}


@api.post("/skills/paper_writing/draft")
def draft_paper_section(request: PaperDraftRequest) -> dict[str, Any]:
    """E6 论文写作助手：自动从知识库检索 + C4 分层摘要拼出 context，
    再调用 paper_writing Skill——用户不用手动整理材料，只需给主题和章节。"""
    try:
        chunks = hybrid_search(
            question=request.topic,
            persist_dir=Path(request.persist_dir),
            collection_name=request.collection_name,
            top_k=request.top_k,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Retrieval failed: {exc}") from exc

    distilled = get_relevant_summaries({chunk.source for chunk in chunks})
    raw_excerpts = "\n\n".join(
        f"[{chunk.source} p{chunk.page_number}] {chunk.text[:400]}" for chunk in chunks
    )
    context = "\n\n".join(part for part in [distilled, raw_excerpts] if part)

    try:
        output = run_skill(
            "paper_writing",
            {
                "section": request.section,
                "topic": request.topic,
                "context": context,
                "experiment_summary": request.experiment_summary,
            },
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {"output": output, "context_used": context}


# ---------------------------------------------------------------------------
# Endpoints: 对比分析报告（E9）
# ---------------------------------------------------------------------------

@api.post("/analysis/compare")
def compare_entities(request: CompareRequest) -> dict[str, Any]:
    """E9 对比分析报告：每个对比对象单独检索证据，合并后让 LLM 生成结构化 Markdown 对比表格。

    分别检索而不是把所有实体拼成一句话一起检索——避免实体之间在同一个 top_k
    名额里互相挤占，导致某个对象的证据被另一个挤掉（同 D3 跨文档问答的设计取舍）。
    """
    persist_dir = Path(request.persist_dir)
    entity_chunks: dict[str, list[Any]] = {}
    try:
        for entity in request.entities:
            entity_chunks[entity] = hybrid_search(
                question=entity,
                persist_dir=persist_dir,
                collection_name=request.collection_name,
                top_k=request.top_k_per_entity,
            )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Retrieval failed: {exc}") from exc

    if all(len(chunks) == 0 for chunks in entity_chunks.values()):
        raise HTTPException(
            status_code=404, detail="No evidence found for any of the given entities."
        )

    citations: list[dict[str, Any]] = []
    evidence_blocks: list[str] = []
    citation_counter = 1
    for entity, chunks in entity_chunks.items():
        if not chunks:
            evidence_blocks.append(f"### {entity}\n（知识库中未找到相关证据）")
            continue
        lines = []
        for chunk in chunks:
            label = f"S{citation_counter}"
            citation_counter += 1
            lines.append(f"[{label}]（来源：{chunk.source} 第{chunk.page_number}页）{chunk.text[:500]}")
            citations.append({
                "label": label,
                "entity": entity,
                "source": chunk.source,
                "page_number": chunk.page_number,
                "chunk_id": chunk.chunk_id,
            })
        evidence_blocks.append(f"### {entity}\n" + "\n\n".join(lines))

    evidence_text = "\n\n".join(evidence_blocks)
    entities_label = "、".join(request.entities)

    messages = [
        {
            "role": "system",
            "content": (
                "你是科研助手，负责基于给定证据撰写多个方法/模型之间的对比分析报告。"
                "只能依据提供的证据陈述事实，某个对象在某个维度上证据不足时要明确写"
                "「证据不足」，禁止编造证据中没有出现的细节。输出必须是合法的 Markdown，"
                "正文包含一个对比表格：行是「核心思想」「关键创新」「性能表现」「局限性」"
                "四个维度，列是各个对比对象；引用证据时用 [S1] 这样的编号标注，"
                "表格后可以加一小段简短总结。"
            ),
        },
        {
            "role": "user",
            "content": f"对比分析对象：{entities_label}\n\n证据：\n{evidence_text}",
        },
    ]

    try:
        report = generate_chat_completion(messages=messages)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM generation failed: {exc}") from exc

    return {
        "entities": request.entities,
        "report": report,
        "citations": citations,
    }


# ---------------------------------------------------------------------------
# Endpoints: 论文文件下载
# ---------------------------------------------------------------------------

@api.get("/files/{filename}")
def serve_paper_file(filename: str):
    """从 papers/ 目录返回论文 PDF 文件。"""
    file_path = PAPERS_DIR / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(file_path, media_type="application/pdf", filename=filename)
