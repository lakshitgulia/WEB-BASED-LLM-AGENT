import re

from langgraph.types import interrupt

from app.graph.state import GraphState
from app.llm_gateway import dispatch
from app.schemas import (
    AMBIGUOUS_INTENT_QUESTION,
    AnswerWithCitations,
    Citation,
    IntentClassification,
    StandaloneQuery,
    consulted_sources,
)
from app.services import (
    colpali_service,
    contextualization_service,
    docling_service,
    embedding_service,
    intent_classifier_service,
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


def intent_classify_node(state: GraphState) -> dict:
    """DPR §20.6. Only ever invoked on prompt-present attachment turns —
    the caller (wired centrally into app/graph/pipeline.py's routing, not
    by this workstream — see this module's brief) is responsible for
    skipping this node entirely on prompt-absent turns; §20.2's
    handle_attachment pseudocode short-circuits before the classifier
    would ever run when `not query or not query.strip()`.

    Reads state["prompt"], NOT state.get("standalone_query"), even though
    the latter reads as "more contextualized." This is a deliberate
    judgment call, made without visibility into the eventual central
    wiring: DPR §20.1's flowchart puts intent_classify directly on the
    HASQ -> IC edge, straight after extraction, with no query-
    contextualization step shown on that edge at all — contextualization
    is its own, separately-routed node (query_contextualization_node,
    untouched by this workstream) that this workstream cannot assume runs
    before intent_classify on an attachment turn, or in what order, once
    the three concurrent Phase 9 workstreams are integrated. Depending on
    state["standalone_query"] here would risk a KeyError if the final
    wiring invokes this node first. state["prompt"] is always present the
    moment an attachment turn starts (set by the endpoint before
    graph.ainvoke — see app/graph/state.py), which makes it the safe,
    defensible choice for this workstream in isolation.

    Calls dispatch.generate_structured_router_only() (this workstream's
    new, additive dispatch.py function) rather than generate_structured():
    DPR §20.6 requires the intent classifier to skip Gemini unconditionally
    to conserve its daily quota, not just fall through to it on failure.
    """
    prompt = state["prompt"]
    extracted_content = state["extracted_content"]
    rendered_prompt = intent_classifier_service.build_prompt(prompt, extracted_content)
    result = dispatch.generate_structured_router_only(rendered_prompt, IntentClassification)
    return {"intent": result.intent}


# DPR §20.6/v11 — the resumed choice's literal values (ChatResumeRequest.choice,
# app/schemas.py) map onto exactly the same `intent` values a confident
# classification would have produced, so nothing downstream needs to know or
# care whether `intent` came from intent_classify_node or from this ask/resume
# round trip.
_AMBIGUOUS_CHOICE_TO_INTENT = {
    "web_search": "web_only",
    "document_only": "doc_only",
}


def ask_web_or_doc_node(state: GraphState) -> dict:
    """DPR §20.6/v11 (Phase 9 Workstream D) — reached only when
    intent_classify_node (Workstream C) returned intent="ambiguous". The
    IC --"ambiguous"--> this node edge is central app/graph/pipeline.py
    routing, wired later by the parent session once this workstream and its
    two siblings are all ready (same precedent already set by
    intent_classify_node's own docstring) — this workstream builds the node
    and the pause/resume mechanism only, and does not touch pipeline.py.

    Mechanism, verified live against this project's installed
    langgraph==1.2.11 (backend/venv/.../langgraph/types.py's interrupt()
    source, plus a real StateGraph + InMemorySaver round trip — not assumed
    from memory; see tests/test_ask_web_or_doc_node.py):

    - The first time this node runs for a given task, interrupt(value)
      raises GraphInterrupt, which halts graph.ainvoke()/astream() for the
      whole run. The caller gets back a plain dict containing a
      '__interrupt__' key (a tuple/list of Interrupt objects, each with a
      `.value`) merged with whatever state earlier nodes already produced
      this turn — e.g. {'extracted_content': ..., 'intent': 'ambiguous',
      '__interrupt__': [Interrupt(value={'question': ..., 'options': [...]},
      id=...)]}. This requires a checkpointer (already true here — every
      turn already threads thread_id=session_id through a real saver, see
      app/memory/checkpointer.py) — interrupt() literally cannot work
      without one.
    - To continue, the caller calls graph.ainvoke(Command(resume=<value>),
      config) again on the SAME thread_id. LangGraph then *re-executes this
      node's function body from the top*; interrupt() returns <value>
      instead of raising this time, and the rest of the function runs
      normally, merging its return dict into the checkpointed state exactly
      like any other node. This is why the node is a single straight-line
      function with no side effects before the interrupt() call — anything
      above it would silently re-run on every resume too.

    Live-verified gotchas that shaped app/core/concurrency.py's resume
    entry point (run_resume_chat_turn) rather than being handled here:
    resuming a thread_id with no pending interrupt is NOT an error on its
    own — an unknown thread_id silently starts a brand-new paused run, and
    an already-completed thread silently replays its last cached result.
    Neither is desirable for a stale/wrong session_id, so
    run_resume_chat_turn checks graph.aget_state(config) for a genuinely
    pending interrupt before ever calling Command(resume=...).

    Translates the resumed choice into exactly the state shape a confident
    classification would have produced. An invalid choice raises rather
    than silently defaulting — defense in depth only: POST /chat/resume's
    ChatResumeRequest.choice (app/schemas.py) is already a Literal of just
    these two values, so FastAPI/Pydantic rejects anything else (including
    "both") with a 422 before a resume ever reaches this node.
    """
    choice = interrupt({"question": AMBIGUOUS_INTENT_QUESTION, "options": list(_AMBIGUOUS_CHOICE_TO_INTENT)})
    if choice not in _AMBIGUOUS_CHOICE_TO_INTENT:
        raise ValueError(f"invalid ambiguous-intent choice: {choice!r}")
    return {"intent": _AMBIGUOUS_CHOICE_TO_INTENT[choice]}


_NO_PROMPT_QUERY_KEYWORD_COUNT = 5


def no_prompt_attachment_node(state: GraphState) -> dict:
    """DPR §20.2/§20.6 (§20.6's flow 2, "prompt absent") — the no-prompt
    attachment flow's entry point. Only ever invoked when an attachment
    turn has no accompanying query (the caller — wired centrally into
    app/graph/pipeline.py's routing, not by this workstream, alongside two
    sibling workstreams; see docling_extract_node/intent_classify_node's
    docstrings for the same precedent) is responsible for routing here
    instead of intent_classify_node in that case. There is nothing for
    this node to classify: §20.2's pseudocode fixes the outcome
    (`web_only_no_doc`) by the rule itself the moment `not query or not
    query.strip()`, so intent_classify is skipped entirely rather than
    called and ignored.

    Runs keyword_extraction.extract() (the same YAKE pipeline every other
    node already uses — see keyword_extraction_node) against
    state["extracted_content"] ALONE — never the query, since there isn't
    one — then synthesizes a standalone_query string so the existing,
    UNMODIFIED web_search_node -> rank_filter_node -> chunk_embed_retrieve_node
    -> generate_node chain can run downstream exactly as it does for a
    normal text turn. That chain never reads state["extracted_content"]
    (chunk_embed_retrieve_node only ever chunks state["filtered_results"],
    i.e. web results), which is what structurally guarantees the document
    is fully analyzed for keywords but never chunked/embedded/cited here —
    see test_no_prompt_attachment_node.py for the end-to-end proof.

    `standalone_query` synthesis: extract() already returns YAKE's
    keywords/keyphrases best-first (ascending score, deduped). The full
    ranked list is kept in `keywords` for downstream BM25 ranking
    (rank_filter_node scores search results against every keyword, so more
    terms there is strictly more signal). But `standalone_query` is the
    literal string handed to Tavily as a search query, where a long
    keyword dump reads as noise rather than a query — so it's built from
    only the top `_NO_PROMPT_QUERY_KEYWORD_COUNT` (5) keywords/keyphrases,
    space-joined into a short keyword-style phrase (e.g. "revenue growth
    fiscal year 2024 quarterly earnings"). This is a plain search-engine
    style query, not a grammatical sentence — Tavily (like any search
    engine) doesn't need one, and YAKE's top candidates are already the
    document's most salient terms.

    Empty-extraction edge case (DPR §18's flagged, explicitly unmitigated
    gap: a near-blank/garbled extraction yielding too few or no usable
    keywords): if extract() returns [], this returns standalone_query="" —
    deliberately, not a placeholder/fallback string. DPR §18 says a
    minimum-keyword-count guard "likely" belongs here but is undecided,
    and §20.2's own pseudocode locates the actual failure handling
    (`RouteDecision(mode="failed", ...)`) AFTER web_search() is called, at
    the central routing layer — not inside keyword extraction. Inventing a
    guard/placeholder here would mean silently deciding behavior (retry?
    a fabricated non-empty query? skip search entirely?) that belongs to
    that central wiring and to Workstream F's unified failure handling,
    and would risk exactly the kind of silent substitution DPR §20.6's
    "never guess, always surface" rule forbids. Left unguarded, this
    honestly propagates: the unmodified web_search_node calls
    search_service.search("") next, which — live-verified this session —
    raises SearchServiceError("Error 400: Query is missing.") immediately,
    a loud, surfaced failure rather than a swallowed one. See
    test_no_prompt_attachment_node.py for both the direct assertion and
    the live-verified proof of that downstream behavior.
    """
    keywords = keyword_extraction.extract(state["extracted_content"])
    if not keywords:
        return {"keywords": [], "standalone_query": ""}

    standalone_query = " ".join(keywords[:_NO_PROMPT_QUERY_KEYWORD_COUNT])
    return {"keywords": keywords, "standalone_query": standalone_query}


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
