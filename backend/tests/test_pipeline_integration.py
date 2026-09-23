"""Phase 9 central integration (app/graph/pipeline.py) — the shared
query-presence and intent-based routing that wires Workstreams C
(intent_classify), D (ambiguous-ask/resume), and E (no-prompt flow)
together, plus the document-chunking path for doc_only/both and the
unified web-search-failure handling DPR §20.6 requires across both
attachment flows.

Runs against the REAL, fully-wired build_graph() — no shortcuts, no
minimal test graphs — since the whole point is proving the actual
routing decisions, not each node in isolation (that's what
test_docling_extract_node.py / test_intent_classify_node.py /
test_ask_web_or_doc_node.py / test_no_prompt_attachment_node.py already
do). LLM/search/embedding seams are mocked the same way
test_attachment_pipeline.py and test_graph_pipeline.py already do.
"""

import asyncio
import uuid

from langchain_core.embeddings import DeterministicFakeEmbedding
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph.pipeline import build_graph
from app.schemas import AnswerWithCitations, Citation, IntentClassification
from app.services.search_service import SearchResult

DOCUMENT_TEXT = "Section 7: Either party may terminate this agreement with 30 days written notice."

WEB_RESULTS = [
    SearchResult(
        title="Contract Termination Clauses Explained",
        url="https://example.com/termination-clauses",
        content="Standard termination clauses typically require 30 to 90 days written notice.",
    ),
]


class FakeStructuredLLM:
    """Stands in for llm_service._build_llm in generate_node's gemini_only
    path -- every test in this file uses gemini_only=True so real
    Gemini/gateway calls are never attempted for the generation step
    itself (only the intent classifier, mocked separately per test, is
    exercised as "the LLM call this file cares about").
    """

    def invoke(self, prompt):
        return AnswerWithCitations(
            answer="Termination requires 30 days notice [1].",
            citations=[Citation(index=1, url="https://example.com/termination-clauses", title="Termination clauses")],
        )


def _base_mocks(mocker):
    mocker.patch("app.services.search_service.search", return_value=WEB_RESULTS)
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=DeterministicFakeEmbedding(size=32))
    mocker.patch("app.services.llm_service._build_llm", return_value=FakeStructuredLLM())
    mocker.patch("app.memory.chat_log.append_message")


def _run_graph(mocker, initial_state: dict):
    _base_mocks(mocker)
    thread_id = f"test-thread-{uuid.uuid4().hex}"
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}
    result = asyncio.run(graph.ainvoke(initial_state | {"session_id": thread_id, "turn_id": "turn-1"}, config=config))
    return result, config, graph


def _attachment(filename="report.pdf") -> dict:
    return {"filename": filename, "content_type": "application/pdf", "data": b"%PDF-1.4 fake bytes"}


def _mock_docling(mocker, quality_ok=True):
    return mocker.patch(
        "app.graph.nodes.docling_service.extract",
        return_value=mocker.Mock(text=DOCUMENT_TEXT, num_pages=1, avg_chars_per_page=500, quality_ok=quality_ok),
    )


def _mock_intent(mocker, intent: str):
    return mocker.patch(
        "app.llm_gateway.dispatch.generate_structured_router_only",
        return_value=IntentClassification(intent=intent),
    )


# --- doc_only: never touches web search, chunks/cites the document itself ------------------


def test_doc_only_intent_never_touches_web_search_and_cites_the_document(mocker):
    _mock_docling(mocker)
    _mock_intent(mocker, "doc_only")
    search_spy = mocker.patch("app.services.search_service.search")

    result, _config, _graph = _run_graph(
        mocker, {"prompt": "What is the notice period?", "gemini_only": True, "attachment": _attachment()}
    )

    search_spy.assert_not_called()
    assert result["intent"] == "doc_only"
    assert result["web_search_status"] == "skipped_doc_only"
    assert result["ranked_results"] == []
    assert result["retrieved_chunks"], "expected the document itself to be chunked/retrieved"
    assert result["retrieved_chunks"][0].url == "attachment://report.pdf"
    assert result["answer"]
    # Gap 1 closure, end-to-end through the real graph (not just the node-
    # level unit tests in test_citation_assembly_node.py): a genuine
    # doc_only citation carries the real retrieved chunk text as `snippet`.
    assert result["citations"][0].url == "attachment://report.pdf"
    assert DOCUMENT_TEXT in result["citations"][0].snippet
    # True positive (Phase 9 bugfix): a genuine doc_only answer DID actually
    # use the document, via attachment_chunk_embed_retrieve_node -- so
    # ingested_via must still correctly show it, not just stop showing it
    # for the false-positive cases below.
    assert result["ingested_via"] == "docling"


def test_document_citation_snippet_and_web_search_status_survive_into_the_persisted_chat_log(mocker):
    """Gap 1 + Gap 2 closure: what persist_turn_node actually hands
    chat_log.append_message must be the SAME snippet citation_assembly_node
    resolved (not silently dropped, not re-derived differently) AND the
    real web_search_status this turn produced -- both previously only
    lived in-memory for the duration of one turn, so a reloaded past
    session showed neither.
    """
    _mock_docling(mocker)
    _mock_intent(mocker, "doc_only")
    mocker.patch("app.services.search_service.search")
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=DeterministicFakeEmbedding(size=32))
    mocker.patch("app.services.llm_service._build_llm", return_value=FakeStructuredLLM())
    append_spy = mocker.patch("app.memory.chat_log.append_message")

    thread_id = f"test-thread-{uuid.uuid4().hex}"
    graph = build_graph(InMemorySaver())
    result = asyncio.run(
        graph.ainvoke(
            {
                "prompt": "What is the notice period?",
                "gemini_only": True,
                "attachment": _attachment(),
                "session_id": thread_id,
                "turn_id": "turn-1",
            },
            config={"configurable": {"thread_id": thread_id}},
        )
    )

    assistant_call = next(c for c in append_spy.call_args_list if c.kwargs.get("role") == "assistant")
    persisted_citations = assistant_call.kwargs["citations"]
    assert persisted_citations[0]["url"] == "attachment://report.pdf"
    assert persisted_citations[0]["snippet"] == result["citations"][0].snippet
    assert DOCUMENT_TEXT in persisted_citations[0]["snippet"]
    assert assistant_call.kwargs["web_search_status"] == result["web_search_status"] == "skipped_doc_only"


# --- web_only: keywords from query+content combined, existing web-only chunking ------------


def test_web_only_intent_combines_query_and_document_for_keywords_then_uses_only_web_chunks(mocker):
    _mock_docling(mocker)
    _mock_intent(mocker, "web_only")
    _base_mocks(mocker)

    keyword_spy = mocker.patch(
        "app.services.keyword_extraction.extract",
        side_effect=lambda text: ["termination", "notice"],
    )

    result, _config, _graph = _run_graph(
        mocker, {"prompt": "What is the notice period?", "gemini_only": True, "attachment": _attachment()}
    )

    # attachment_keyword_extraction_node combines standalone_query + extracted_content.
    combined_call = keyword_spy.call_args_list[-1]
    assert "What is the notice period?" in combined_call.args[0]
    assert DOCUMENT_TEXT in combined_call.args[0]

    assert result["intent"] == "web_only"
    assert result["web_search_status"] == "ran"
    assert result["retrieved_chunks"][0].url == "https://example.com/termination-clauses"
    assert result["answer"]
    # Regression (pre-existing bug, found live during Workstream H
    # verification, fixed alongside it): this answer never reaches
    # attachment_chunk_embed_retrieve_node, so it must never claim
    # ingested_via="docling" -- the document was extracted (docling ran)
    # but never actually used to produce this answer. Previously
    # ingested_via was set unconditionally by docling_extract_node and
    # blindly forwarded to ChatResponse regardless, which made the
    # frontend's "From your document" badge show up on a pure web_only
    # answer.
    assert "ingested_via" not in result


# --- both: document AND web results chunked/embedded together -----------------------------


class _SpyEmbeddings:
    """Wraps a real (fake) embeddings object and records every text it's
    asked to embed -- DeterministicFakeEmbedding is a pydantic model, so
    it can't take an ad-hoc monkeypatched attribute directly.
    """

    def __init__(self, inner):
        self._inner = inner
        self.embedded_texts: list[str] = []

    def embed_documents(self, texts):
        self.embedded_texts.extend(texts)
        return self._inner.embed_documents(texts)

    def embed_query(self, text):
        return self._inner.embed_query(text)


def test_both_intent_chunks_document_and_web_results_together(mocker):
    _mock_docling(mocker)
    _mock_intent(mocker, "both")

    spy = _SpyEmbeddings(DeterministicFakeEmbedding(size=32))
    mocker.patch("app.services.search_service.search", return_value=WEB_RESULTS)
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=spy)
    mocker.patch("app.services.llm_service._build_llm", return_value=FakeStructuredLLM())
    mocker.patch("app.memory.chat_log.append_message")

    thread_id = f"test-thread-{uuid.uuid4().hex}"
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}
    result = asyncio.run(
        graph.ainvoke(
            {
                "prompt": "What is the notice period?",
                "gemini_only": True,
                "attachment": _attachment(),
                "session_id": thread_id,
                "turn_id": "turn-1",
            },
            config=config,
        )
    )

    assert result["intent"] == "both"
    assert result["web_search_status"] == "ran"
    # ranked_results was set by the real rank_filter_node (web search ran),
    # NOT overwritten to [] by attachment_chunk_embed_retrieve_node.
    assert result["ranked_results"], "expected rank_filter_node's real web results to survive"

    embedded_blob = " ".join(spy.embedded_texts)
    assert "Section 7" in embedded_blob or "30 days" in embedded_blob  # document text reached embedding
    assert "termination clauses" in embedded_blob.lower() or "30 to 90 days" in embedded_blob  # web text too

    chunk_urls = {chunk.url for chunk in result["chunks"]}
    assert "attachment://report.pdf" in chunk_urls
    assert "https://example.com/termination-clauses" in chunk_urls
    # True positive (Phase 9 bugfix): "both" DOES reach
    # attachment_chunk_embed_retrieve_node, so ingested_via must still
    # correctly show it.
    assert result["ingested_via"] == "docling"


# --- ambiguous: real pause, real resume, through the FULL production graph -----------------


def test_ambiguous_intent_pauses_then_resuming_web_search_routes_through_the_web_only_path(mocker):
    _mock_docling(mocker)
    _mock_intent(mocker, "ambiguous")

    result, config, graph = _run_graph(
        mocker, {"prompt": "What is the notice period?", "gemini_only": True, "attachment": _attachment()}
    )

    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["options"] == ["web_search", "document_only"]

    resumed = asyncio.run(graph.ainvoke(Command(resume="web_search"), config=config))

    assert "__interrupt__" not in resumed
    assert resumed["intent"] == "web_only"
    assert resumed["web_search_status"] == "ran"
    assert resumed["retrieved_chunks"][0].url == "https://example.com/termination-clauses"
    assert resumed["answer"]


def test_ambiguous_intent_pauses_then_resuming_document_only_routes_through_the_doc_only_path(mocker):
    _mock_docling(mocker)
    _mock_intent(mocker, "ambiguous")
    search_spy = mocker.patch("app.services.search_service.search")

    result, config, graph = _run_graph(
        mocker, {"prompt": "What is the notice period?", "gemini_only": True, "attachment": _attachment()}
    )
    assert "__interrupt__" in result
    search_spy.reset_mock()

    resumed = asyncio.run(graph.ainvoke(Command(resume="document_only"), config=config))

    search_spy.assert_not_called()
    assert resumed["intent"] == "doc_only"
    assert resumed["retrieved_chunks"][0].url == "attachment://report.pdf"
    assert resumed["answer"]
    assert resumed["ingested_via"] == "docling"  # true positive: this path does use the document


# --- no-prompt flow: routes past query_contextualization AND intent_classify entirely ------


def test_no_prompt_attachment_turn_skips_contextualization_and_intent_classify_entirely(mocker):
    _mock_docling(mocker)
    classify_spy = mocker.patch("app.llm_gateway.dispatch.generate_structured_router_only")
    contextualize_spy = mocker.patch("app.llm_gateway.dispatch.generate_structured")

    result, _config, _graph = _run_graph(mocker, {"prompt": "", "gemini_only": True, "attachment": _attachment()})

    classify_spy.assert_not_called()
    contextualize_spy.assert_not_called()
    assert "intent" not in result
    assert result["web_search_status"] == "ran"
    assert result["answer"]
    # Regression (same pre-existing bug as the web_only case): the document
    # is analyzed for keywords only here, never chunked/cited (see this
    # node's docstring) -- attachment_chunk_embed_retrieve_node never runs,
    # so ingested_via must not claim "docling" on this answer either.
    assert "ingested_via" not in result


# --- unified web-search-failure handling: identical in both flows --------------------------


def test_search_failure_pauses_with_the_identical_offer_in_both_attachment_flows(mocker):
    """Phase 9 Workstream F: a real search failure no longer answers
    immediately -- it pauses (interrupt()), telling the user plainly AND
    offering the document fallback in one combined ask, identical wording
    regardless of which flow reached it.
    """
    _mock_docling(mocker)
    mocker.patch("app.memory.chat_log.append_message")

    from app.services.search_service import SearchServiceError

    mocker.patch("app.services.search_service.search", side_effect=SearchServiceError("simulated Tavily outage"))

    # Flow 1: no-prompt.
    thread_a = f"test-thread-{uuid.uuid4().hex}"
    graph_a = build_graph(InMemorySaver())
    result_no_prompt = asyncio.run(
        graph_a.ainvoke(
            {
                "prompt": "",
                "gemini_only": True,
                "attachment": _attachment("a.pdf"),
                "session_id": thread_a,
                "turn_id": "t1",
            },
            config={"configurable": {"thread_id": thread_a}},
        )
    )

    # Flow 2: prompt-present, web_only.
    _mock_intent(mocker, "web_only")
    thread_b = f"test-thread-{uuid.uuid4().hex}"
    graph_b = build_graph(InMemorySaver())
    result_web_only = asyncio.run(
        graph_b.ainvoke(
            {
                "prompt": "What is the notice period?",
                "gemini_only": True,
                "attachment": _attachment("b.pdf"),
                "session_id": thread_b,
                "turn_id": "t1",
            },
            config={"configurable": {"thread_id": thread_b}},
        )
    )

    # Both PAUSE, never answer immediately or silently fall back.
    assert "__interrupt__" in result_no_prompt
    assert "__interrupt__" in result_web_only
    question_a = result_no_prompt["__interrupt__"][0].value["question"]
    question_b = result_web_only["__interrupt__"][0].value["question"]
    assert question_a == question_b, "the literal, user-facing offer must be identical, not two independently-worded ones"
    assert "wasn't able to search the web" in question_a
    assert result_no_prompt["__interrupt__"][0].value["options"] == ["use_document", "decline"]
    assert result_web_only["__interrupt__"][0].value["options"] == ["use_document", "decline"]

    # Declining ends the turn with the plain notice alone -- no silent
    # document fallback, no citations, no retrieved chunks either way.
    declined_a = asyncio.run(graph_a.ainvoke(Command(resume="decline"), config={"configurable": {"thread_id": thread_a}}))
    declined_b = asyncio.run(graph_b.ainvoke(Command(resume="decline"), config={"configurable": {"thread_id": thread_b}}))
    assert declined_a["answer"] == declined_b["answer"]
    assert declined_a["citations"] == []
    assert declined_b["citations"] == []
    assert declined_a["retrieved_chunks"] == []
    assert declined_b["retrieved_chunks"] == []


def _run_graph_with_failing_search(mocker, initial_state: dict):
    """Like _run_graph, but with search_service.search raising for real,
    for the duration of the initial (pausing) call. NOT _run_graph +
    a follow-up mocker.patch: _run_graph's own _base_mocks call would
    silently win and mask the failure if the error-mock were applied
    before it, since the later mocker.patch call is the one that sticks.
    """
    from app.services.search_service import SearchServiceError

    mocker.patch("app.services.embedding_service._build_embeddings", return_value=DeterministicFakeEmbedding(size=32))
    mocker.patch("app.services.llm_service._build_llm", return_value=FakeStructuredLLM())
    mocker.patch("app.memory.chat_log.append_message")
    search_spy = mocker.patch(
        "app.services.search_service.search", side_effect=SearchServiceError("simulated outage")
    )

    thread_id = f"test-thread-{uuid.uuid4().hex}"
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}
    result = asyncio.run(graph.ainvoke(initial_state | {"session_id": thread_id, "turn_id": "turn-1"}, config=config))
    return result, config, graph, search_spy


def test_declining_the_document_offer_never_touches_the_document_content(mocker):
    _mock_docling(mocker)

    result, config, graph, _search_spy = _run_graph_with_failing_search(
        mocker, {"prompt": "", "gemini_only": True, "attachment": _attachment()}
    )
    assert "__interrupt__" in result

    declined = asyncio.run(graph.ainvoke(Command(resume="decline"), config=config))

    assert "intent" not in declined  # never routed toward a doc_only-style answer
    assert declined["retrieved_chunks"] == []
    # The specific bug this checkpoint fixes: declining never reaches
    # attachment_chunk_embed_retrieve_node, so ChatResponse.ingested_via
    # (which reads this same key straight off the graph result -- see
    # app/core/concurrency.py) must not claim "docling" on an answer that
    # never touched the document. This is what stopped the frontend's
    # "From your document" badge from showing on the declined message.
    assert "ingested_via" not in declined


def test_accepting_the_document_offer_routes_through_the_same_doc_only_answer_path(mocker):
    """DPR §20.6/v11: "use_document" resumes into exactly the shape a
    confident doc_only classification (or the ambiguous-ask's
    "document_only" choice) already produces -- attachment_chunk_embed_retrieve_node,
    the same node, not a second document-answering implementation.
    """
    _mock_docling(mocker)
    _mock_intent(mocker, "web_only")

    result, config, graph, search_spy = _run_graph_with_failing_search(
        mocker, {"prompt": "What is the notice period?", "gemini_only": True, "attachment": _attachment()}
    )
    assert "__interrupt__" in result
    search_spy.reset_mock()

    accepted = asyncio.run(graph.ainvoke(Command(resume="use_document"), config=config))

    search_spy.assert_not_called()  # no second search attempt on acceptance
    assert accepted["intent"] == "doc_only"
    # The real, already-failed search status must survive -- NOT overwritten
    # to "skipped_doc_only" (that label would misrepresent what happened:
    # a search WAS attempted and failed, the user just chose the document
    # afterward).
    assert accepted["web_search_status"] == "failed"
    assert accepted["retrieved_chunks"][0].url == "attachment://report.pdf"
    assert accepted["answer"]
    # True positive: accepting DOES reach attachment_chunk_embed_retrieve_node,
    # so ingested_via must still correctly show it -- this checkpoint's fix
    # must not turn a genuine document answer into a false negative either.
    assert accepted["ingested_via"] == "docling"


def test_invalid_document_offer_choice_raises_instead_of_silently_defaulting(mocker):
    import pytest

    _mock_docling(mocker)

    result, config, graph, _search_spy = _run_graph_with_failing_search(
        mocker, {"prompt": "", "gemini_only": True, "attachment": _attachment()}
    )
    assert "__interrupt__" in result

    with pytest.raises(ValueError, match="invalid search-failure document-offer choice"):
        asyncio.run(graph.ainvoke(Command(resume="web_search"), config=config))  # D's choice, not F's


# --- regression: a non-attachment turn is still completely unaffected ----------------------


def test_non_attachment_turn_still_never_touches_any_phase_9_node(mocker):
    docling_spy = mocker.patch("app.services.docling_service.extract")
    classify_spy = mocker.patch("app.llm_gateway.dispatch.generate_structured_router_only")

    result, _config, _graph = _run_graph(mocker, {"prompt": "What is the notice period?", "gemini_only": True})

    docling_spy.assert_not_called()
    classify_spy.assert_not_called()
    assert "intent" not in result
    assert "web_search_status" not in result  # unchanged, pre-Phase-9 shape
    assert result["answer"]


def test_non_attachment_turn_persists_a_null_web_search_status_not_a_guessed_one(mocker):
    """Gap 2 closure regression: persist_turn_node's state.get(...) must
    correctly persist None for the pre-Phase-9 path (which never sets this
    key at all -- see the test above), not error out or invent a value.
    """
    append_spy = mocker.patch("app.memory.chat_log.append_message")
    mocker.patch("app.services.search_service.search", return_value=WEB_RESULTS)
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=DeterministicFakeEmbedding(size=32))
    mocker.patch("app.services.llm_service._build_llm", return_value=FakeStructuredLLM())

    thread_id = f"test-thread-{uuid.uuid4().hex}"
    graph = build_graph(InMemorySaver())
    asyncio.run(
        graph.ainvoke(
            {"prompt": "What is the notice period?", "gemini_only": True, "session_id": thread_id, "turn_id": "turn-1"},
            config={"configurable": {"thread_id": thread_id}},
        )
    )

    assistant_call = next(c for c in append_spy.call_args_list if c.kwargs.get("role") == "assistant")
    assert assistant_call.kwargs["web_search_status"] is None
