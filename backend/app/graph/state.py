from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.schemas import Citation
from app.services.embedding_service import RetrievedChunk
from app.services.search_service import SearchResult


class AttachmentInput(TypedDict):
    """The raw upload the endpoint hands the graph (DPR §10/§20.1) — set by
    POST /chat/attachment before graph.ainvoke; absent/None for every other
    (text-only) turn.
    """

    filename: str
    content_type: str
    data: bytes


class GraphState(TypedDict, total=False):
    session_id: str
    turn_id: str
    prompt: str
    # Phase 8: True only for the eval harness (backend/eval/run_eval.py) —
    # keeps generation/contextualization Gemini-only (bypassing the gateway's
    # Groq/OpenRouter/HF fallback) so a scored run never silently mixes in a
    # different model's answer. False (default) for real traffic, which goes
    # through app/llm_gateway/dispatch.py normally. See app/graph/nodes.py.
    gemini_only: bool
    # Phase 9 Workstream A: set by the endpoint before graph.ainvoke when
    # this turn has an uploaded file; absent/None for a normal text-only
    # turn. Routes START -> docling_extract instead of straight into
    # query_contextualization (see app/graph/pipeline.py::_route_from_start).
    attachment: AttachmentInput | None
    # Set by docling_extract_node (app/graph/nodes.py). Not yet consumed by
    # anything downstream in this workstream — see that node's docstring.
    extracted_content: str
    ingested_via: Literal["docling", "colpali_vision"]
    # Set ONLY when ColPali was needed but unavailable (DPR §20.4) and
    # docling_extract_node degraded to Docling's own (possibly poor) text
    # instead of refusing. None/absent on every other turn, including a
    # clean docling or a successful colpali_vision extraction.
    extraction_notice: str | None
    chat_history: Annotated[list[BaseMessage], add_messages]
    standalone_query: str
    keywords: list[str]
    raw_results: list[SearchResult]
    ranked_results: list[SearchResult]  # full top-10, ranked, nothing dropped — DPR §9 "sources consulted"
    filtered_results: list[SearchResult]
    chunks: list[RetrievedChunk]
    retrieved_chunks: list[RetrievedChunk]
    answer: str
    citations: list[Citation]
    # Phase 9 Workstream C: set by intent_classify_node (app/graph/nodes.py),
    # DPR §20.6. Only ever populated on prompt-present attachment turns —
    # absent/None on prompt-absent attachment turns (the classifier is
    # bypassed entirely there, §20.2) and on ordinary non-attachment turns.
    # Consumed by pipeline.py's central routing (Phase 9 integration) to
    # branch after intent_classify_node/ask_web_or_doc_node.
    intent: Literal["doc_only", "web_only", "both", "ambiguous"]
    # Phase 9 central integration (DPR §9's own field, reused verbatim, not
    # invented here): "ran" (web_search_node completed normally) / "failed"
    # (web_search_node caught a real failure on an attachment turn — see
    # that node's docstring) / "skipped_doc_only" (doc_only intent never
    # reaches web_search_node at all). Absent on a normal, non-attachment
    # turn (unchanged — web_search_node only ever sets this when
    # state.get("attachment") is truthy). Threaded through the graph for
    # routing; NOT yet persisted to chat_log (DPR §9's own flagged gap —
    # no migration tool exists for the new messages-table columns it
    # describes, so this stays graph-internal for now).
    web_search_status: Literal["ran", "failed", "skipped_doc_only"]
