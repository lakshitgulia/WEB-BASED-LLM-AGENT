from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class Citation(BaseModel):
    index: int
    url: str
    title: str


class SourceConsulted(BaseModel):
    """One entry of the full ranked top-10 search results for a turn — DPR
    §9. A superset of `citations`: every cited source is also here, but
    most of these were never cited (dropped by filter_ranked, or ranked
    low by the retrieval step), and this is what lets the UI show the user
    everything that was actually searched, not only what the model quoted.
    """

    rank: int
    url: str
    title: str


def consulted_sources(ranked_results) -> list[SourceConsulted]:
    """The one place a graph state's `ranked_results` becomes the API's
    `sources_consulted` list (rank is 1-based, in ranked order) — used by the
    live response, the SSE `done` event, and what gets persisted.
    """
    return [SourceConsulted(rank=rank, url=r.url, title=r.title) for rank, r in enumerate(ranked_results, start=1)]


class AnswerWithCitations(BaseModel):
    """Exact shape the LLM's structured output is constrained to (DPR §5)."""

    answer: str = Field(description="The answer, with inline [n] citation markers.")
    citations: list[Citation] = Field(description="Sources actually cited in the answer.")


class StandaloneQuery(BaseModel):
    """Structured output for the query contextualization node (DPR §4.2)."""

    standalone_query: str = Field(
        description="The question rewritten to be self-contained, or returned unchanged if it already was."
    )


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    sources_consulted: list[SourceConsulted]
    session_id: str
    # Phase 9 Workstream A: "docling" / "colpali_vision" on POST
    # /chat/attachment, populated from that turn's graph state. Stays None
    # (the backward-compatible default) on /chat, /chat/stream, and
    # /chat/batch, which never touch an attachment.
    ingested_via: str | None = None


class ChatBatchRequest(BaseModel):
    requests: list[ChatRequest]


class CitationOut(BaseModel):
    citation_id: str
    url: str
    title: str
    snippet: str | None = None


class SourceConsultedOut(BaseModel):
    consulted_source_id: str
    rank: int
    url: str
    title: str


class SessionOut(BaseModel):
    session_id: str
    title: str
    updated_at: datetime


class SessionRename(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class MessageOut(BaseModel):
    message_id: str
    role: str
    content: str
    created_at: datetime
    citations: list[CitationOut]
    sources_consulted: list[SourceConsultedOut]
