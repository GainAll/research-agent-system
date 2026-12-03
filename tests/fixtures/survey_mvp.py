from __future__ import annotations

from research_agent.api.server import PaperResultPayload
from research_agent.core.query import RetrievedChunk


def paper_payload(
    *,
    title: str = "Attention Is All You Need",
    source: str = "arxiv",
    paper_id: str = "1706.03762",
    pdf_url: str | None = "https://arxiv.org/pdf/1706.03762.pdf",
    arxiv_id: str | None = "1706.03762",
    mode: str = "frontier",
) -> PaperResultPayload:
    return PaperResultPayload(
        title=title,
        authors=["Example Author"],
        year=2017,
        abstract="A transformer paper.",
        citation_count=1000,
        source=source,
        paper_id=paper_id,
        pdf_url=pdf_url,
        arxiv_id=arxiv_id,
        mode=mode,
    )


def retrieved_chunk(source: str = "paper.pdf", chunk_id: str = "c1") -> RetrievedChunk:
    return RetrievedChunk(
        text="Transformer models use self-attention as evidence.",
        source=source,
        page_number=1,
        chunk_id=chunk_id,
        distance=0.1,
    )
