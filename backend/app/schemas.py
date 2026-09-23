from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


class Citation(BaseModel):
    index: int
    url: str
    title: str
    # Phase 9 gap closure: only set when `url` uses the synthetic
    # "attachment://<filename>" scheme (app/graph/nodes.py::
    # attachment_chunk_embed_retrieve_node) -- that scheme isn't a real,
    # navigable link, so the frontend needs the actual retrieved chunk text
    # to show something genuinely useful instead of a dead link. None for
    # every real web citation, which already has a working url and needs
    # nothing extra.
    snippet: str | None = None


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


class IntentClassification(BaseModel):
    """Structured output for the intent classifier (DPR §20.6). Reasons
    over a document's extracted content plus a query, on prompt-present
    attachment turns only, to decide what the turn's answer should draw
    on. `ambiguous` is a real, expected outcome, not a fallback of last
    resort — DPR §20.6/v11 is explicit that the classifier must answer
    honestly when it genuinely cannot decide, rather than being biased
    toward `both` or `web_only` to avoid admitting uncertainty.
    """

    intent: Literal["doc_only", "web_only", "both", "ambiguous"] = Field(
        description=(
            "doc_only: the query is clearly answerable from the document content alone; "
            "no web search is needed. web_only: the query is clearly unrelated to the "
            "document, or needs live/current information the document cannot contain. "
            "both: the query genuinely needs the document AND a web search together to "
            "answer well. ambiguous: you genuinely cannot confidently decide between the "
            "other three options — use this honestly whenever you are unsure, rather than "
            "guessing 'both' or 'web_only' to avoid admitting uncertainty."
        )
    )


# Phase 9 Workstream D (DPR §20.6/v11): on ambiguous intent the system stops
# and asks exactly this binary question -- no "both" (even though "both" is
# a valid *confident* classifier outcome elsewhere), no open-ended third
# option. AMBIGUOUS_INTENT_CHOICES' two literal strings are what the
# frontend must echo back verbatim as ChatResumeRequest.choice.
AMBIGUOUS_INTENT_QUESTION = "Would you like me to search the web, or should I answer using only your uploaded document?"
AMBIGUOUS_INTENT_CHOICES: tuple[str, str] = ("web_search", "document_only")

# Phase 9 Workstream F (DPR §20.6): the second, distinct pause point --
# reached only after a REAL web-search failure on an attachment turn (never
# automatic, never silent). A different question from the ambiguous-intent
# one above (there is no "search the web" option here -- the web search
# already failed), so its own literal choices, not reused across the two.
SEARCH_FAILURE_DOCUMENT_OFFER_QUESTION = (
    "I wasn't able to search the web for this right now — the search service isn't responding. "
    "Would you like me to answer using your uploaded document instead?"
)
SEARCH_FAILURE_DOCUMENT_OFFER_CHOICES: tuple[str, str] = ("use_document", "decline")


class ChatChoicePrompt(BaseModel):
    """What ChatResponse.awaiting_choice carries when a turn has paused,
    waiting on the user's answer to a binary question -- one shared shape
    for BOTH of this phase's pause points: DPR §20.6/v11's ambiguous-intent
    ask (app/graph/nodes.py::ask_web_or_doc_node, AMBIGUOUS_INTENT_CHOICES)
    and DPR §20.6's search-failure document-fallback offer
    (report_search_failure_node, SEARCH_FAILURE_DOCUMENT_OFFER_CHOICES).
    `options` always holds exactly the two values for whichever question is
    actually pending -- never a third, open-ended option in either case.
    The frontend sends one of `options` back verbatim as POST
    /chat/resume's ChatResumeRequest.choice.
    """

    question: str
    options: list[Literal["web_search", "document_only", "use_document", "decline"]]


class ChatResumeRequest(BaseModel):
    """POST /chat/resume's request body (Phase 9 Workstreams D and F, DPR
    §20.6/v11). `session_id` identifies the paused turn -- it is the same
    session_id ChatResponse returned when the turn paused, and doubles as
    the graph checkpointer's thread_id (see app/graph/pipeline.py::run).
    `choice` is restricted to exactly the four literal values this phase's
    two pause points use between them; Pydantic's Literal rejects anything
    else -- including "both" or free text -- with a 422 before it ever
    reaches the graph. Whichever node is actually paused validates that the
    resumed value is one of *its own* two choices (see
    ask_web_or_doc_node/report_search_failure_node) -- this Literal alone
    doesn't distinguish which pause point a value is meant for.
    """

    session_id: str
    choice: Literal["web_search", "document_only", "use_document", "decline"]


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
    # Phase 9 Workstreams D and F (DPR §20.6/v11): set INSTEAD of a normal
    # answer when this turn paused on either of this phase's two binary
    # asks -- ambiguous intent (D) or a search-failure document-fallback
    # offer (F) -- awaiting the user's choice via POST /chat/resume.
    # `answer`/`citations`/`sources_consulted` are empty placeholders on a
    # paused response, not a real (possibly guessed) answer. None (the
    # backward-compatible default) on every normal completed turn,
    # including every /chat, /chat/stream, and /chat/batch response, and a
    # completed (non-paused) /chat/attachment or /chat/resume response.
    awaiting_choice: ChatChoicePrompt | None = None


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
