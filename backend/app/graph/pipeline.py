from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    ask_web_or_doc_node,
    attachment_chunk_embed_retrieve_node,
    attachment_keyword_extraction_node,
    chunk_embed_retrieve_node,
    citation_assembly_node,
    docling_extract_node,
    generate_node,
    intent_classify_node,
    keyword_extraction_node,
    no_prompt_attachment_node,
    persist_turn_node,
    query_contextualization_node,
    rank_filter_node,
    report_search_failure_node,
    web_search_node,
)
from app.graph.state import AttachmentInput, GraphState
from app.memory.checkpointer import get_checkpointer


def _route_from_start(state: GraphState) -> str:
    """DPR §3 stage 1a / §20.1: an attachment turn runs docling_extract
    first, always; a normal text-only turn (the overwhelming majority)
    skips it entirely and must behave byte-for-byte as it did before Phase
    9 — see test_graph_pipeline.py's no-attachment regression test.
    """
    return "docling_extract" if state.get("attachment") else "query_contextualization"


def _route_after_docling_extract(state: GraphState) -> str:
    """DPR §20.1's HASQ ("query text present?") check, immediately after
    extraction, before query_contextualization even runs — an empty/
    whitespace-only prompt has nothing to contextualize against, and DPR
    §20.6's prompt-absent flow bypasses both contextualization and
    intent_classify entirely, not just intent_classify.
    """
    return "query_contextualization" if state["prompt"].strip() else "no_prompt_attachment"


def _route_after_query_contextualization(state: GraphState) -> str:
    """Only an attachment turn (which has just been through
    docling_extract, so it's genuinely a prompt-present attachment turn at
    this point — the prompt-absent case already branched away in
    _route_after_docling_extract) goes to intent_classify. Every ordinary
    non-attachment turn continues to keyword_extraction exactly as it did
    before Phase 9 — this is the one conditional edge on the path every
    pre-Phase-9 turn already takes, so preserving that exact fallback is
    the whole regression-safety guarantee for the non-attachment case.
    """
    return "intent_classify" if state.get("attachment") else "keyword_extraction"


_INTENT_ROUTES = {
    "ambiguous": "ask_web_or_doc",
    "doc_only": "attachment_chunk_embed_retrieve",
    "web_only": "attachment_keyword_extraction",
    "both": "attachment_keyword_extraction",
}


def _route_by_intent(state: GraphState) -> str:
    """Shared by BOTH intent_classify_node's outgoing edge (a confident
    classification) and ask_web_or_doc_node's outgoing edge (a resumed
    ambiguous-intent choice) — both nodes set state["intent"] to exactly
    the same four-value shape (DPR §20.6/v11), so one routing function
    correctly handles either source. ask_web_or_doc_node never actually
    produces "ambiguous" itself (see its own docstring), so the
    "ambiguous" branch is only ever reached from intent_classify_node in
    practice, but declaring it for both keeps this function total rather
    than assuming that invariant silently.
    """
    return _INTENT_ROUTES[state["intent"]]


def _route_after_web_search(state: GraphState) -> str:
    """DPR §20.6's unified web-search-failure rule: web_search_node (see
    its own docstring) sets web_search_status="failed" only on an
    attachment turn where the search genuinely errored or returned
    nothing usable — absent entirely on every non-attachment turn, which
    is what makes .get(...) != "failed" the correct, regression-safe
    default for the pre-Phase-9 path.
    """
    return "report_search_failure" if state.get("web_search_status") == "failed" else "rank_filter"


def _route_after_search_failure_ask(state: GraphState) -> str:
    """Only evaluated after report_search_failure_node's interrupt() has
    actually been resumed (the first, pausing call halts the graph run
    entirely — this function is never reached for it, same as
    _route_by_intent for ask_web_or_doc_node's first call). DPR §20.6,
    Workstream F: "use_document" resumes with intent="doc_only" set,
    routed into the same document-answer path a confident doc_only
    classification uses; "decline" resumes with a plain answer already
    set, routed straight to persist_turn — the turn is over either way,
    with no generate_node/citation_assembly_node pass for the declined
    case (there's nothing to generate from or cite).
    """
    return "attachment_chunk_embed_retrieve" if state.get("intent") == "doc_only" else "persist_turn"


def _route_after_rank_filter(state: GraphState) -> str:
    """Only the "both" intent needs document chunks combined with the
    just-ranked web results (attachment_chunk_embed_retrieve_node) — every
    other case (an ordinary non-attachment turn, an attachment "web_only"
    turn, or the prompt-absent flow, none of which ever set intent="both")
    continues to the existing, unmodified chunk_embed_retrieve_node
    exactly as before.
    """
    return "attachment_chunk_embed_retrieve" if state.get("intent") == "both" else "chunk_embed_retrieve"


def build_graph(checkpointer):
    graph = StateGraph(GraphState)
    graph.add_node("docling_extract", docling_extract_node)
    graph.add_node("query_contextualization", query_contextualization_node)
    graph.add_node("intent_classify", intent_classify_node)
    graph.add_node("ask_web_or_doc", ask_web_or_doc_node)
    graph.add_node("no_prompt_attachment", no_prompt_attachment_node)
    graph.add_node("attachment_keyword_extraction", attachment_keyword_extraction_node)
    graph.add_node("attachment_chunk_embed_retrieve", attachment_chunk_embed_retrieve_node)
    graph.add_node("report_search_failure", report_search_failure_node)
    graph.add_node("keyword_extraction", keyword_extraction_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("rank_filter", rank_filter_node)
    graph.add_node("chunk_embed_retrieve", chunk_embed_retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("citation_assembly", citation_assembly_node)
    graph.add_node("persist_turn", persist_turn_node)

    graph.add_conditional_edges(START, _route_from_start, ["docling_extract", "query_contextualization"])
    graph.add_conditional_edges(
        "docling_extract", _route_after_docling_extract, ["query_contextualization", "no_prompt_attachment"]
    )
    graph.add_conditional_edges(
        "query_contextualization", _route_after_query_contextualization, ["intent_classify", "keyword_extraction"]
    )
    graph.add_conditional_edges(
        "intent_classify", _route_by_intent, list(set(_INTENT_ROUTES.values()) | {"ask_web_or_doc"})
    )
    graph.add_conditional_edges(
        "ask_web_or_doc", _route_by_intent, list(set(_INTENT_ROUTES.values()) | {"ask_web_or_doc"})
    )
    graph.add_edge("no_prompt_attachment", "web_search")
    graph.add_edge("attachment_keyword_extraction", "web_search")
    graph.add_conditional_edges("web_search", _route_after_web_search, ["report_search_failure", "rank_filter"])
    graph.add_conditional_edges(
        "rank_filter", _route_after_rank_filter, ["attachment_chunk_embed_retrieve", "chunk_embed_retrieve"]
    )
    graph.add_conditional_edges(
        "report_search_failure", _route_after_search_failure_ask, ["attachment_chunk_embed_retrieve", "persist_turn"]
    )
    graph.add_edge("attachment_chunk_embed_retrieve", "generate")
    graph.add_edge("keyword_extraction", "web_search")
    graph.add_edge("chunk_embed_retrieve", "generate")
    graph.add_edge("generate", "citation_assembly")
    graph.add_edge("citation_assembly", "persist_turn")
    graph.add_edge("persist_turn", END)

    return graph.compile(checkpointer=checkpointer)


# (saver, compiled graph) — rebuilt if the process-wide saver is replaced
# (close_checkpointer() then get_checkpointer()), so a compiled graph can
# never keep pointing at a closed connection.
_compiled: tuple | None = None


async def get_graph():
    global _compiled
    saver = await get_checkpointer()
    if _compiled is None or _compiled[0] is not saver:
        _compiled = (saver, build_graph(saver))
    return _compiled[1]


async def run(
    prompt: str,
    session_id: str,
    turn_id: str,
    gemini_only: bool = False,
    attachment: AttachmentInput | None = None,
) -> GraphState:
    """`gemini_only=True` is for the eval harness only — see
    app/graph/state.py. Real traffic (app/core/concurrency.py) always uses
    the default, which goes through the Phase 8 gateway.

    `attachment` is None for every existing caller (POST /chat, /chat/batch,
    /chat/stream) — identical to before this parameter existed. Only POST
    /chat/attachment (Phase 9 Workstream A) passes one, which routes this
    turn through docling_extract first (see _route_from_start above).
    """
    graph = await get_graph()
    config = {"configurable": {"thread_id": session_id}}
    return await graph.ainvoke(
        {
            "prompt": prompt,
            "session_id": session_id,
            "turn_id": turn_id,
            "gemini_only": gemini_only,
            "attachment": attachment,
        },
        config=config,
    )
