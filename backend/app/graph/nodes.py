import re

from app.graph.state import GraphState
from app.schemas import Citation, consulted_sources
from app.services import (
    contextualization_service,
    embedding_service,
    keyword_extraction,
    llm_client,
    llm_service,
    ranking_service,
    search_service,
)

_CITATION_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def query_contextualization_node(state: GraphState) -> dict:
    standalone_query = contextualization_service.contextualize(state["prompt"], state.get("chat_history", []))
    return {"standalone_query": standalone_query}


def keyword_extraction_node(state: GraphState) -> dict:
    return {"keywords": keyword_extraction.extract(state["standalone_query"])}


def web_search_node(state: GraphState) -> dict:
    # Don't spend Tavily/embedding quota on a turn whose final answer can't
    # be generated: refuse now if today's generation budget is already spent.
    llm_client.ensure_generation_capacity()
    return {"raw_results": search_service.search(state["standalone_query"])}


def rank_filter_node(state: GraphState) -> dict:
    ranked = ranking_service.rank(state["raw_results"], state["keywords"])
    return {
        "ranked_results": [rr.result for rr in ranked],
        "filtered_results": ranking_service.filter_ranked(ranked),
    }


def chunk_embed_retrieve_node(state: GraphState) -> dict:
    result = embedding_service.embed_and_retrieve(
        state["standalone_query"],
        state["filtered_results"],
        keywords=state["keywords"],
        session_id=state["session_id"],
        turn_id=state["turn_id"],
    )
    return {"chunks": result.chunks, "retrieved_chunks": result.retrieved_chunks}


def generate_node(state: GraphState) -> dict:
    result = llm_service.generate_answer(state["standalone_query"], state["retrieved_chunks"], keywords=state["keywords"])
    return {"answer": result.answer, "citations": result.citations}


def citation_assembly_node(state: GraphState) -> dict:
    """Resolve each cited index to the actual retrieved chunk, then collapse
    citations that share a URL into one user-facing entry.

    Citations stay chunk-level internally up to this point — each LLM-cited
    index maps to one specific retrieved chunk, which is what lets the next
    step catch a hallucinated url/title (grounding precision). But a
    reference list that shows the same article three times under different
    numbers reads as a bug to a user, not a feature, so externally we dedupe
    to one entry per source and remap the answer's [n] markers to match.
    """
    retrieved = state["retrieved_chunks"]
    resolved = []
    for citation in state["citations"]:
        position = citation.index - 1
        if 0 <= position < len(retrieved):
            chunk = retrieved[position]
            resolved.append(Citation(index=citation.index, url=chunk.url, title=chunk.title))
        else:
            # Model cited an out-of-range index — keep it rather than guessing.
            resolved.append(citation)

    deduped_answer, deduped_citations = _dedupe_citations_and_remap_markers(state["answer"], resolved)
    return {"answer": deduped_answer, "citations": deduped_citations}


def _dedupe_citations_and_remap_markers(answer: str, citations: list[Citation]) -> tuple[str, list[Citation]]:
    old_index_to_new: dict[int, int] = {}
    url_to_new_index: dict[str, int] = {}
    deduped: list[Citation] = []

    for citation in citations:
        new_index = url_to_new_index.get(citation.url)
        if new_index is None:
            new_index = len(deduped) + 1
            url_to_new_index[citation.url] = new_index
            deduped.append(Citation(index=new_index, url=citation.url, title=citation.title))
        old_index_to_new[citation.index] = new_index

    def _remap(match: re.Match) -> str:
        old_numbers = [int(n.strip()) for n in match.group(1).split(",")]
        new_numbers = []
        for old_number in old_numbers:
            new_number = old_index_to_new.get(old_number, old_number)
            if new_number not in new_numbers:
                new_numbers.append(new_number)
        return "[" + ", ".join(str(n) for n in new_numbers) + "]"

    remapped_answer = _CITATION_MARKER_RE.sub(_remap, answer)
    return remapped_answer, deduped


def persist_turn_node(state: GraphState) -> dict:
    """DPR §3 stage 10 — persist turn: append the user message and the final
    (deduped) assistant answer+citations to the durable chat log, and append
    both messages to the checkpointed chat_history so the next turn on this
    thread sees them.
    """
    from langchain_core.messages import AIMessage, HumanMessage

    from app.memory import chat_log

    session_id = state["session_id"]

    citations_payload = []
    for citation in state["citations"]:
        matching_chunk = next((chunk for chunk in state["retrieved_chunks"] if chunk.url == citation.url), None)
        snippet = matching_chunk.text[:200] if matching_chunk else None
        citations_payload.append({"url": citation.url, "title": citation.title, "snippet": snippet})

    sources_consulted_payload = [s.model_dump() for s in consulted_sources(state["ranked_results"])]

    chat_log.append_message(session_id, role="user", content=state["prompt"])
    chat_log.append_message(
        session_id,
        role="assistant",
        content=state["answer"],
        citations=citations_payload,
        sources_consulted=sources_consulted_payload,
    )

    return {
        "chat_history": [
            HumanMessage(content=state["prompt"]),
            AIMessage(content=state["answer"]),
        ]
    }
