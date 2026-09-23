"""Pipeline wiring for docling_extract_node (DPR §3 stage 1a, §20.1).

1. Regression: a turn with NO attachment must never touch docling_extract
   or Docling at all, and must behave exactly as it did before Phase 9 —
   the "byte-for-byte identical" requirement.
2. A turn WITH an attachment and a query routes through docling_extract
   first, then into the real central routing (Phase 9 integration):
   query_contextualization -> intent_classify -> ... -> generate, with
   extracted_content actually reaching the classifier and (for a
   web-eligible intent) generation. The exhaustive per-intent/per-branch
   coverage (doc_only/web_only/both/ambiguous, the no-prompt flow, search
   failure) lives in test_pipeline_integration.py — this file stays
   focused on docling_extract_node's own routing.

LLM/search/embedding seams are mocked the same way test_graph_pipeline.py
already does; docling_service.extract is mocked here too (its own real-
Docling behavior is covered by test_docling_service.py and
test_docling_extract_node.py) so this file stays focused on routing.
"""

import asyncio
import uuid

from langchain_core.embeddings import DeterministicFakeEmbedding
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.pipeline import build_graph
from app.schemas import AnswerWithCitations, Citation
from app.services.search_service import SearchResult

QUERY = "What are the main applications of quantum computing?"

RAW_RESULTS = [
    SearchResult(
        title="Quantum Computing Applications in Cryptography",
        url="https://example.com/quantum-crypto",
        content=(
            "Quantum computing applications in cryptography allow breaking classical "
            "encryption schemes using quantum algorithms like Shor's algorithm for "
            "factoring large numbers."
        ),
    ),
]


class FakeStructuredLLM:
    def invoke(self, prompt):
        return AnswerWithCitations(
            answer="Quantum computing has several applications [1].",
            citations=[Citation(index=1, url="https://example.com/quantum-crypto", title="Quantum crypto")],
        )


def _run_graph(mocker, initial_state: dict):
    spy = DeterministicFakeEmbedding(size=32)
    mocker.patch("app.services.search_service.search", return_value=RAW_RESULTS)
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=spy)
    mocker.patch("app.services.llm_service._build_llm", return_value=FakeStructuredLLM())
    mocker.patch("app.memory.chat_log.append_message")

    thread_id = f"test-thread-{uuid.uuid4().hex}"
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}
    return asyncio.run(graph.ainvoke(initial_state | {"session_id": thread_id, "turn_id": "turn-1"}, config=config))


def test_a_turn_with_no_attachment_never_touches_docling_extract_node_or_docling(mocker):
    docling_spy = mocker.patch("app.services.docling_service.extract")
    colpali_spy = mocker.patch("app.services.colpali_service.describe_scanned_document")

    result = _run_graph(mocker, {"prompt": QUERY, "gemini_only": True})

    docling_spy.assert_not_called()
    colpali_spy.assert_not_called()
    assert "extracted_content" not in result
    assert "ingested_via" not in result
    # Same shape/behavior as the pre-Phase-9 pipeline (test_graph_pipeline.py).
    assert result["answer"]
    assert result["citations"][0].url == "https://example.com/quantum-crypto"


def test_a_turn_with_no_attachment_key_at_all_behaves_identically_to_an_explicit_none(mocker):
    """Existing callers (app/core/concurrency.py pre-Phase-9 call sites, and
    every graph test written before this change) never set `attachment` in
    the initial state dict at all — only Phase 9's run() sets it explicitly
    to None. Both must route the same way.
    """
    docling_spy = mocker.patch("app.services.docling_service.extract")

    result = _run_graph(mocker, {"prompt": QUERY, "gemini_only": True})  # no "attachment" key whatsoever

    docling_spy.assert_not_called()
    assert result["answer"]


def test_a_turn_with_an_attachment_routes_through_docling_extract_first_then_into_intent_classify(mocker):
    """Phase 9 central integration: an attachment turn with a query no
    longer falls through to the plain keyword_extraction/web_search chain
    unaware of the document — it now genuinely reaches intent_classify_node
    with the real extracted_content. Full per-intent branch coverage lives
    in test_pipeline_integration.py; this test just confirms
    docling_extract_node's own output correctly reaches that point.
    """
    from app.schemas import IntentClassification

    docling_extract_spy = mocker.patch(
        "app.graph.nodes.docling_service.extract",
        return_value=mocker.Mock(text="Extracted PDF body text.", num_pages=1, avg_chars_per_page=500, quality_ok=True),
    )
    colpali_spy = mocker.patch("app.graph.nodes.colpali_service.describe_scanned_document")
    classify_spy = mocker.patch(
        "app.llm_gateway.dispatch.generate_structured_router_only",
        return_value=IntentClassification(intent="web_only"),
    )

    attachment = {"filename": "report.pdf", "content_type": "application/pdf", "data": b"%PDF-1.4 fake bytes"}
    result = _run_graph(mocker, {"prompt": QUERY, "gemini_only": True, "attachment": attachment})

    docling_extract_spy.assert_called_once_with(b"%PDF-1.4 fake bytes", "report.pdf")
    colpali_spy.assert_not_called()  # good-quality docling text, no need for the vision fallback
    assert result["extracted_content"] == "Extracted PDF body text."
    assert result["extraction_method"] == "docling"
    assert result["extraction_notice"] is None

    classify_spy.assert_called_once()
    (classify_prompt, _schema), _ = classify_spy.call_args
    assert "Extracted PDF body text." in classify_prompt  # the real extracted_content reached the classifier

    assert result["intent"] == "web_only"
    assert result["answer"]
    assert result["citations"][0].url == "https://example.com/quantum-crypto"
    # Regression (pre-existing bug, found live during Workstream H
    # verification): a web_only answer never reaches
    # attachment_chunk_embed_retrieve_node, so it must never claim
    # ingested_via="docling" either — the document was extracted but never
    # actually used to answer. ChatResponse.ingested_via reads this same
    # key straight off the graph result (app/core/concurrency.py), so this
    # is also what stops the frontend's "From your document" badge from
    # showing on an answer that isn't from the document.
    assert "ingested_via" not in result
