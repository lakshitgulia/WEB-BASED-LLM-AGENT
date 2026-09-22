import re

from app.graph.state import GraphState
from app.llm_gateway import dispatch
from app.schemas import AnswerWithCitations, Citation, StandaloneQuery, consulted_sources
from app.services import (
    colpali_service,
    contextualization_service,
    docling_service,
    embedding_service,
    keyword_extraction,
    llm_client,
    llm_service,
    ranking_service,
    search_service,
)

_CITATION_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# DPR §20.4/§18: the two ColPali-unavailable degradation notices must stay
# genuinely distinct — never a generic error — so the user can tell a
# structural (non-Mac) limitation from a fixable (service not started) one.
_COLPALI_NOTICE_BY_REASON = {
    "non_mac": (
        "Full support for scanned/image-based documents requires a Mac-only feature not "
        "available in this environment; extraction was attempted but may be incomplete."
    ),
    "service_not_running": (
        "Full scanned-document support needs the local ColPali service — please start it "
        "and try again. Showing best-effort extraction for now."
    ),
}


def docling_extract_node(state: GraphState) -> dict:
    """DPR §20.1/§20.2/§20.4 — always the first node on an attachment turn
    (see app/graph/pipeline.py::_route_from_start). Runs Docling on the
    uploaded file; if the extracted text clears the quality threshold, uses
    it directly. Otherwise falls back to ColPali's vision description, and
    if ColPali itself is unavailable, degrades to Docling's own (possibly
    poor) text rather than refusing — the system never refuses on this path,
    it only ever degrades with an honest, reason-specific notice.

    NOT yet consumed downstream: `extracted_content`/`ingested_via` just sit
    in state after this node runs. query_contextualization -> ... ->
    generate proceed exactly as they do today, unaware any of this
    happened — wiring extracted_content into intent classification and
    doc/web routing is Workstream C/D/E/F's job, not this one's.
    """
    attachment = state["attachment"]
    docling_result = docling_service.extract(attachment["data"], attachment["filename"])

    if docling_result.quality_ok:
        return {
            "extracted_content": docling_result.text,
            "ingested_via": "docling",
            "extraction_notice": None,
        }

    try:
        vision_description = colpali_service.describe_scanned_document(attachment["data"], attachment["filename"])
    except colpali_service.ColPaliUnavailable as exc:
        return {
            "extracted_content": docling_result.text,
            "ingested_via": "docling",
            "extraction_notice": _COLPALI_NOTICE_BY_REASON[exc.reason],
        }

    return {
        "extracted_content": vision_description,
        "ingested_via": "colpali_vision",
        "extraction_notice": None,
    }


def query_contextualization_node(state: GraphState) -> dict:
    """`gemini_only` (the eval harness only, DPR-scored runs — see
    app/graph/state.py) uses contextualization_service directly, unchanged,
    Gemini-only. Real traffic goes through the Phase 8 gateway
    (app/llm_gateway/dispatch.py): Gemini first, falling through to
    Groq/OpenRouter/HF only if every Gemini key fails — the same skip-when-
    no-history shortcut applies either way, since there's nothing to
    contextualize against on a session's first turn.
    """
    chat_history = state.get("chat_history", [])
    if not chat_history:
        return {"standalone_query": state["prompt"]}
    if state.get("gemini_only"):
        standalone_query = contextualization_service.contextualize(state["prompt"], chat_history)
    else:
        prompt = contextualization_service.build_prompt(state["prompt"], chat_history)
        standalone_query = dispatch.generate_structured(prompt, StandaloneQuery).standalone_query
    return {"standalone_query": standalone_query}


def keyword_extraction_node(state: GraphState) -> dict:
    return {"keywords": keyword_extraction.extract(state["standalone_query"])}


def web_search_node(state: GraphState) -> dict:
    # Don't spend Tavily/embedding quota on a turn whose final answer can't
    # be generated: refuse now if today's generation budget is already spent.
    # Only for gemini_only (the eval harness) — real traffic can still be
    # served by the gateway's Groq/OpenRouter/HF fallback even when every
    # Gemini key is exhausted, so refusing early here would wrongly reject
    # a turn the gateway could actually still answer.
    if state.get("gemini_only"):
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
    """`gemini_only` (the eval harness — see app/graph/state.py) calls
    llm_service.generate_answer directly, unchanged, Gemini-only: a scored
    run must never silently mix in a Groq/OpenRouter/HF answer. Real
    traffic goes through the Phase 8 gateway (app/llm_gateway/dispatch.py):
    identical Gemini call on success (same build_structured_llm +
    invoke_structured code path), falling through to the cloud Router only
    when every Gemini key fails.
    """
    if state.get("gemini_only"):
        result = llm_service.generate_answer(state["standalone_query"], state["retrieved_chunks"], keywords=state["keywords"])
    else:
        prompt = llm_service.build_prompt(state["standalone_query"], state["retrieved_chunks"], keywords=state["keywords"])
        result = dispatch.generate_structured(prompt, AnswerWithCitations)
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
