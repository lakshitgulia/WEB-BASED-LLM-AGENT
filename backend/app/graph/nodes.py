import re

from langgraph.types import interrupt

from app.graph.state import GraphState
from app.llm_gateway import dispatch
from app.schemas import (
    AMBIGUOUS_INTENT_QUESTION,
    SEARCH_FAILURE_DOCUMENT_OFFER_CHOICES,
    SEARCH_FAILURE_DOCUMENT_OFFER_QUESTION,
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
    recency,
    search_service,
)

_CITATION_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A marker immediately followed by one or more literal repeats of itself
# (whitespace only in between) -- not two DIFFERENT markers back to back
# ("[1][2]"), and not the same index reused in a later, separate sentence.
_ADJACENT_DUPLICATE_MARKER_RE = re.compile(r"(\[\d+(?:\s*,\s*\d+)*\])(?:\s*\1)+")

# The synthetic scheme attachment_chunk_embed_retrieve_node gives a
# document-sourced chunk (DPR §20.1) -- not a real, navigable URL. Shared
# with citation_assembly_node so a document-sourced Citation can carry its
# real chunk text as `snippet` instead of the frontend trying to link to it.
ATTACHMENT_URL_SCHEME = "attachment://"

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

    Sets `extraction_method` (HOW extraction happened), not `ingested_via`
    (WHETHER that content ends up in the final answer) — the two used to be
    the same field, set here unconditionally, and blindly forwarded to
    ChatResponse regardless of whether the document was ever actually used.
    That was a real bug (a web_only answer, or a declined search-failure
    offer, showed a "from your document" badge despite never touching the
    document). `ingested_via` is now set only by
    attachment_chunk_embed_retrieve_node, the one node that actually folds
    this content into an answer — see its docstring and GraphState's.
    """
    attachment = state["attachment"]
    docling_result = docling_service.extract(attachment["data"], attachment["filename"])

    if docling_result.quality_ok:
        return {
            "extracted_content": docling_result.text,
            "extraction_method": "docling",
            "extraction_notice": None,
        }

    try:
        vision_description = colpali_service.describe_scanned_document(attachment["data"], attachment["filename"])
    except colpali_service.ColPaliUnavailable as exc:
        return {
            "extracted_content": docling_result.text,
            "extraction_method": "docling",
            "extraction_notice": _COLPALI_NOTICE_BY_REASON[exc.reason],
        }

    return {
        "extracted_content": vision_description,
        "extraction_method": "colpali_vision",
        "extraction_notice": None,
    }


def intent_classify_node(state: GraphState) -> dict:
    """DPR §20.6. Only ever invoked on prompt-present attachment turns —
    app/graph/pipeline.py's central routing skips this node entirely on
    prompt-absent turns; §20.2's handle_attachment pseudocode short-circuits
    before the classifier would ever run when `not query or not
    query.strip()`.

    Reads state["standalone_query"], not state["prompt"] (resolved during
    Phase 9's central integration — see pipeline.py's ordering, which
    always runs query_contextualization_node before this node on an
    attachment turn with a query): the classifier should reason over the
    SAME fully-resolved question the rest of the pipeline treats as
    canonical, not the raw, possibly-pronoun-laden original prompt (e.g. a
    follow-up like "does this match what it says?" on a multi-turn
    attachment conversation). Originally read state["prompt"] when this
    node was built in isolation (Workstream C) without visibility into the
    final wiring order — now that the order is fixed centrally,
    standalone_query is always populated by the time this node runs.

    Calls dispatch.generate_structured_router_only() (Workstream C's
    additive dispatch.py function) rather than generate_structured():
    DPR §20.6 requires the intent classifier to skip Gemini unconditionally
    to conserve its daily quota, not just fall through to it on failure.
    """
    query = state["standalone_query"]
    extracted_content = state["extracted_content"]
    rendered_prompt = intent_classifier_service.build_prompt(query, extracted_content)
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


def attachment_keyword_extraction_node(state: GraphState) -> dict:
    """Phase 9 central integration, DPR §20.2's pseudocode: for a
    prompt-present attachment turn whose (confident or resumed) intent is
    "web_only" or "both", keywords come from BOTH the query and the
    document's extracted content together — "keywords = extract_keywords
    (extracted_content, query) # v9: both sources" — more signal than
    either source alone. Reuses keyword_extraction.extract() (the same
    YAKE pipeline every other node already uses) on a combined text blob;
    no second keyword-extraction implementation. Replaces, for this one
    branch, what the plain keyword_extraction_node (unmodified, still used
    by every ordinary non-attachment turn) would otherwise do.
    """
    combined = f"{state['standalone_query']}\n\n{state['extracted_content']}"
    return {"keywords": keyword_extraction.extract(combined)}


def attachment_chunk_embed_retrieve_node(state: GraphState) -> dict:
    """Phase 9 central integration — DPR §20.1's CHUNKDOC reconvergence
    point ("Chunk + embed doc text -> Chroma"), generalized to cover both
    "doc_only" (document alone) and "both" (document + the web results
    already ranked/filtered by rank_filter_node) intents in one node,
    rather than two near-duplicate ones.

    Reuses embedding_service.embed_and_retrieve() completely unmodified —
    no new chunking/embedding logic — by wrapping the document's
    extracted_content as a single synthetic search_service.SearchResult
    (url="attachment://<filename>"). For "both", this synthetic result is
    combined with the real state["filtered_results"] into ONE source list
    passed to embed_and_retrieve, so document and web chunks are chunked,
    embedded, and similarity-searched together and compete for the same
    top-k retrieval slots by actual relevance — not a hardcoded split
    between "some document chunks" and "some web chunks".

    A document-sourced citation's `url` is the synthetic
    ATTACHMENT_URL_SCHEME + "<filename>" scheme, not a real, clickable
    link — citation_assembly_node gives it `snippet` (the real retrieved
    chunk text) instead, which the frontend shows in place of a dead link
    (see Sources.jsx::SourceCard and Citation.snippet's docstring).

    Only ever reads state["filtered_results"] when intent == "both" — for
    "doc_only", web_search_node/rank_filter_node never ran, so
    state["filtered_results"] does not exist and must not be touched.

    Also reached a THIRD way (Phase 9 Workstream F): report_search_failure_node
    resumed with "use_document", which sets intent="doc_only" after a REAL
    search failure — web_search_node already ran (and failed) on that path,
    so web_search_status is already "failed" in state, not absent. Each
    default below is therefore its own independent "not already set" check,
    not one bundled condition — overwriting a real "failed" status with
    "skipped_doc_only" would misrepresent what actually happened (a search
    WAS attempted, and the document is being used only because the user
    explicitly asked after being told it failed — DPR §20.6's fallback
    condition — not because doc_only skipped search from the start).
    """
    attachment = state["attachment"]
    document_source = search_service.SearchResult(
        title=attachment["filename"] or "Uploaded document",
        url=f"{ATTACHMENT_URL_SCHEME}{attachment['filename'] or 'document'}",
        content=state["extracted_content"],
    )
    sources = [document_source]
    if state["intent"] == "both":
        sources += state["filtered_results"]

    result = embedding_service.embed_and_retrieve(
        state["standalone_query"],
        sources,
        keywords=state.get("keywords", []),
        session_id=state["session_id"],
        turn_id=state["turn_id"],
    )
    updates = {
        "chunks": result.chunks,
        "retrieved_chunks": result.retrieved_chunks,
        # Phase 9 bugfix: this is the one node that actually folds document
        # content into the answer, which is why ingested_via is set HERE
        # (copied from docling_extract_node's extraction_method) rather than
        # unconditionally back at extraction time — see GraphState's
        # docstring for the bug this fixes.
        "ingested_via": state["extraction_method"],
    }
    if "ranked_results" not in state:
        # rank_filter_node never ran on either the pure doc_only path or
        # the post-search-failure fallback path — persist_turn_node reads
        # this unconditionally, so it must be defaulted rather than left
        # missing. Never overwrites the real ranked_results "both" already
        # has from rank_filter_node.
        updates["ranked_results"] = []
    if "web_search_status" not in state:
        # Only the pure doc_only path (classifier or ambiguous-ask
        # resolved straight to doc_only, no search ever attempted) reaches
        # this — the search-failure fallback path already has
        # web_search_status="failed" set for real, which must survive
        # unchanged (see this function's docstring).
        updates["web_search_status"] = "skipped_doc_only"
    if "keywords" not in state:
        # DPR §20.2's own pseudocode sets keywords=None for doc_only, and
        # generate_node reads state["keywords"] unconditionally (both its
        # gemini_only and gateway branches) — but the search-failure
        # fallback path already has real keywords set (from whichever of
        # attachment_keyword_extraction_node/no_prompt_attachment_node ran
        # before the failed search), which must survive unchanged too.
        updates["keywords"] = []
    return updates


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

    if not state.get("attachment"):
        # Unchanged, pre-Phase-9 behavior for every ordinary (non-attachment)
        # turn: a Tavily failure propagates as a real exception, exactly as
        # it always has. DPR §20.6's unified "tell the user plainly, don't
        # silently fall back" rule is scoped to the two attachment flows
        # only — this project has no existing handling for a plain-chat
        # search failure, and inventing one here would be an unrelated,
        # unrequested behavior change to an already-working path.
        return {"raw_results": search_service.search(state["standalone_query"])}

    # Phase 9 central integration (DPR §20.6): both attachment flows
    # (prompt-present web_only/both, and prompt-absent) converge on this
    # exact node before diverging again, which is what makes "identical
    # behavior in both flows" achievable with one code path instead of two
    # separately-worded ad-hoc ones. "Errors out or returns nothing usable"
    # (DPR's own phrasing) covers both a real SearchServiceError AND a
    # genuinely empty (but non-erroring) result set — an attachment turn
    # with zero real search grounding is exactly the situation DPR wants
    # surfaced, not silently generated into a citation-free, low-quality
    # answer.
    try:
        raw_results = search_service.search(state["standalone_query"])
    except search_service.SearchServiceError:
        return {"raw_results": [], "web_search_status": "failed"}

    if not raw_results:
        return {"raw_results": [], "web_search_status": "failed"}

    return {"raw_results": raw_results, "web_search_status": "ran"}


_SEARCH_FAILURE_DECLINED_MESSAGE = (
    "I wasn't able to search the web for this right now — the search service isn't responding. "
    "Please try again in a moment."
)

# DPR §20.6/v11 — mirrors _AMBIGUOUS_CHOICE_TO_INTENT's pattern exactly:
# "use_document" resumes into the SAME intent="doc_only" shape a confident
# classification (or the ambiguous-ask's "document_only" choice) would have
# produced, so _route_by_intent (pipeline.py) routes it through the
# existing, unmodified attachment_chunk_embed_retrieve_node -- no second
# "answer from the document" implementation.
_SEARCH_FAILURE_CHOICE_TO_INTENT = {"use_document": "doc_only"}


def report_search_failure_node(state: GraphState) -> dict:
    """DPR §20.6, Phase 9 Workstream F (completing the central-integration
    pass's explicitly flagged remaining scope): "if Tavily errors out or
    returns nothing usable, the system does not silently fall back to the
    document in either flow. It tells the user plainly... and offers to
    answer from the document only if the user explicitly asks — never
    automatically, and never silently."

    Reached only via web_search_node's web_search_status="failed" (both
    attachment flows converge on that one node — see its docstring — so
    this is genuinely one shared ask, not two independently-worded ones).

    Mechanism: identical pattern to ask_web_or_doc_node (DPR §20.6/v11,
    Workstream D) — same interrupt()/Command(resume=...) round trip,
    already proven live against this project's installed langgraph (see
    that node's docstring for the full mechanism writeup; not repeated
    here). The ONE combined interrupt() payload carries both the plain
    failure notice AND the yes/no ask (DPR's "tells the user plainly...
    and offers" is one interaction here, not two separate turns) —
    ChatChoicePrompt.question is the full sentence including the notice.

    Two real outcomes on resume:
    - "use_document": sets intent="doc_only", routed by pipeline.py's
      existing _route_by_intent into attachment_chunk_embed_retrieve_node
      — reusing the exact same document-answer path a confident doc_only
      classification already uses, not a second implementation.
    - "decline": ends the turn with the plain failure notice alone,
      exactly as this node's pre-Workstream-F behavior did — no citations,
      no chunks, generate_node/citation_assembly_node still never run.

    An invalid choice raises rather than silently defaulting — same
    defense-in-depth reasoning as ask_web_or_doc_node: the real barrier is
    ChatResumeRequest.choice's Literal at the API layer, but this project's
    convention (established by Workstream D) is that the node itself never
    silently maps an unrecognized value onto some default outcome either.
    """
    choice = interrupt(
        {
            "question": SEARCH_FAILURE_DOCUMENT_OFFER_QUESTION,
            "options": list(SEARCH_FAILURE_DOCUMENT_OFFER_CHOICES),
        }
    )
    if choice not in SEARCH_FAILURE_DOCUMENT_OFFER_CHOICES:
        raise ValueError(f"invalid search-failure document-offer choice: {choice!r}")

    if choice == "use_document":
        return {"intent": _SEARCH_FAILURE_CHOICE_TO_INTENT[choice]}

    return {
        "answer": _SEARCH_FAILURE_DECLINED_MESSAGE,
        "citations": [],
        "retrieved_chunks": [],
        "ranked_results": [],
    }


def rank_filter_node(state: GraphState) -> dict:
    ranked = ranking_service.rank(state["raw_results"], state["keywords"])
    return {
        "ranked_results": [rr.result for rr in ranked],
        # For a time-bound question, sources outside its window never reach
        # the model (see services/recency.py); "sources consulted" stays whole.
        "filtered_results": recency.filter_to_window(ranking_service.filter_ranked(ranked), state["standalone_query"], recency.today_utc()),
    }


def chunk_embed_retrieve_node(state: GraphState) -> dict:
    result = embedding_service.embed_and_retrieve(
        state["standalone_query"],
        state["filtered_results"],
        keywords=state["keywords"],
        session_id=state["session_id"],
        turn_id=state["turn_id"],
    )
    # Reordered here, not just in the prompt: citation [n] indexes into this list.
    return {"chunks": result.chunks, "retrieved_chunks": recency.newest_first(result.retrieved_chunks)}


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

    Phase 9 gap closure: a document-sourced chunk's `url` uses the
    synthetic ATTACHMENT_URL_SCHEME, not a real link — those citations get
    `snippet=chunk.text` (the actual retrieved excerpt) so the frontend has
    something genuinely useful to show instead of a dead link. Every real
    web citation gets `snippet=None`; it already has a working url.
    """
    retrieved = state["retrieved_chunks"]
    resolved = []
    for citation in state["citations"]:
        position = citation.index - 1
        if 0 <= position < len(retrieved):
            chunk = retrieved[position]
            snippet = chunk.text if chunk.url.startswith(ATTACHMENT_URL_SCHEME) else None
            resolved.append(Citation(index=citation.index, url=chunk.url, title=chunk.title, snippet=snippet))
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
            deduped.append(Citation(index=new_index, url=citation.url, title=citation.title, snippet=citation.snippet))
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
    # Two originally-different indices citing the same URL (e.g. two chunks
    # of one article) both remap to the same deduped index and can land
    # right next to each other -- seen live as "...Core Stage [1][1]."
    # Collapsing them here, not by changing what the model cites, since the
    # model's two markers were legitimate before dedup made them identical.
    remapped_answer = _ADJACENT_DUPLICATE_MARKER_RE.sub(r"\1", remapped_answer)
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

    # Phase 9 gap closure: reuses citation.snippet as citation_assembly_node
    # already set it (the real retrieved-chunk text for a document-sourced
    # citation, None for a real web citation with its own working url) --
    # not re-derived here. A prior version of this function independently
    # re-matched every citation against retrieved_chunks and truncated to
    # 200 chars, for every citation regardless of source; that duplicated
    # citation_assembly_node's own resolution with a different, untested
    # policy, and nothing ever read the result (no frontend code consumed
    # a persisted citation's snippet until this gap closure).
    citations_payload = [{"url": c.url, "title": c.title, "snippet": c.snippet} for c in state["citations"]]

    sources_consulted_payload = [s.model_dump() for s in consulted_sources(state["ranked_results"])]

    chat_log.append_message(session_id, role="user", content=state["prompt"])
    chat_log.append_message(
        session_id,
        role="assistant",
        content=state["answer"],
        citations=citations_payload,
        sources_consulted=sources_consulted_payload,
        # Phase 9 gap closure (DPR's own already-flagged gap): absent
        # entirely on a non-attachment turn (DPR §20.6's status is scoped
        # to the two attachment flows only -- see web_search_node's own
        # docstring), so .get() correctly persists None there, matching
        # its in-memory absence rather than inventing a value.
        web_search_status=state.get("web_search_status"),
    )

    return {
        "chat_history": [
            HumanMessage(content=state["prompt"]),
            AIMessage(content=state["answer"]),
        ]
    }
