from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    chunk_embed_retrieve_node,
    citation_assembly_node,
    docling_extract_node,
    generate_node,
    keyword_extraction_node,
    persist_turn_node,
    query_contextualization_node,
    rank_filter_node,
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


def build_graph(checkpointer):
    graph = StateGraph(GraphState)
    graph.add_node("docling_extract", docling_extract_node)
    graph.add_node("query_contextualization", query_contextualization_node)
    graph.add_node("keyword_extraction", keyword_extraction_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("rank_filter", rank_filter_node)
    graph.add_node("chunk_embed_retrieve", chunk_embed_retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("citation_assembly", citation_assembly_node)
    graph.add_node("persist_turn", persist_turn_node)

    graph.add_conditional_edges(START, _route_from_start, ["docling_extract", "query_contextualization"])
    graph.add_edge("docling_extract", "query_contextualization")
    graph.add_edge("query_contextualization", "keyword_extraction")
    graph.add_edge("keyword_extraction", "web_search")
    graph.add_edge("web_search", "rank_filter")
    graph.add_edge("rank_filter", "chunk_embed_retrieve")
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
