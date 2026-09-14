from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    chunk_embed_retrieve_node,
    citation_assembly_node,
    generate_node,
    keyword_extraction_node,
    persist_turn_node,
    query_contextualization_node,
    rank_filter_node,
    web_search_node,
)
from app.graph.state import GraphState
from app.memory.checkpointer import get_checkpointer


def build_graph(checkpointer=None):
    graph = StateGraph(GraphState)
    graph.add_node("query_contextualization", query_contextualization_node)
    graph.add_node("keyword_extraction", keyword_extraction_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("rank_filter", rank_filter_node)
    graph.add_node("chunk_embed_retrieve", chunk_embed_retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("citation_assembly", citation_assembly_node)
    graph.add_node("persist_turn", persist_turn_node)

    graph.add_edge(START, "query_contextualization")
    graph.add_edge("query_contextualization", "keyword_extraction")
    graph.add_edge("keyword_extraction", "web_search")
    graph.add_edge("web_search", "rank_filter")
    graph.add_edge("rank_filter", "chunk_embed_retrieve")
    graph.add_edge("chunk_embed_retrieve", "generate")
    graph.add_edge("generate", "citation_assembly")
    graph.add_edge("citation_assembly", "persist_turn")
    graph.add_edge("persist_turn", END)

    return graph.compile(checkpointer=checkpointer or get_checkpointer())


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


async def run(prompt: str, session_id: str, turn_id: str) -> GraphState:
    graph = get_graph()
    config = {"configurable": {"thread_id": session_id}}
    return await graph.ainvoke(
        {"prompt": prompt, "session_id": session_id, "turn_id": turn_id},
        config=config,
    )
