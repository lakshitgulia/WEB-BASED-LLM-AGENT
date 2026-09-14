from datetime import datetime

from pydantic import BaseModel, Field


class Citation(BaseModel):
    index: int
    url: str
    title: str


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
    session_id: str


class ChatBatchRequest(BaseModel):
    requests: list[ChatRequest]


class CitationOut(BaseModel):
    citation_id: str
    url: str
    title: str
    snippet: str | None = None


class MessageOut(BaseModel):
    message_id: str
    role: str
    content: str
    created_at: datetime
    citations: list[CitationOut]
