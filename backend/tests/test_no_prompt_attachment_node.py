"""Tests for no_prompt_attachment_node (app/graph/nodes.py, DPR §20.2/§20.6,
Phase 9 Workstream E — the no-prompt attachment flow's keyword/search entry
node).

Three things under test:

1. Real YAKE extraction against real document text, and the standalone_query
   built from it (no mocking of keyword_extraction — same convention as
   test_docling_extract_node.py using real Docling).
2. The DPR §18 "near-blank/garbled extraction" edge case: extract() returning
   [] must NOT be silently papered over with a placeholder query. Proven both
   with a fast, deterministic mock and with one real, live Tavily call
   (opt-in, `pytest -m live`, same convention as test_intent_classifier_live.py).
3. The document-never-cited guarantee (DPR §20.2/§20.6's central claim for
   this workstream), proven end-to-end by chaining this node's real output
   into the actual, unmodified web_search_node -> rank_filter_node ->
   chunk_embed_retrieve_node -> generate_node chain, mocking Tavily/
   embeddings/LLM the same way test_graph_pipeline.py does.
"""

import pytest

from app.graph.nodes import (
    chunk_embed_retrieve_node,
    generate_node,
    no_prompt_attachment_node,
    rank_filter_node,
    web_search_node,
)
from app.schemas import AnswerWithCitations, Citation
from app.services.search_service import SearchResult, SearchServiceError

DOCUMENT_TEXT = """
Internal fiscal year 2024 revenue guidance was driven by strong enterprise
subscription renewal momentum across key regional markets. The board
reviewed quarterly earnings performance and reaffirmed fiscal year guidance,
citing enterprise subscription renewal momentum as the primary driver. The
document also references an internal archival tracking codeword,
zylophant7743, used only for internal recordkeeping purposes.
"""

DOC_MARKER = "zylophant7743"
DOC_ONLY_PHRASE = "internal archival tracking codeword"

# 3 results whose content genuinely overlaps the document-derived keywords
# (so ranking/filtering keeps them, and something real gets embedded and
# cited), plus irrelevant filler -- same "relevant + filler" convention as
# test_graph_pipeline.py's RAW_RESULTS. None of these contain DOC_MARKER or
# any literal sentence from DOCUMENT_TEXT: any leak of those into the final
# answer/citations/retrieved_chunks could only have come from the document
# itself, which this flow must never touch downstream of this node.
RELEVANT_WEB_RESULTS = [
    SearchResult(
        title="Enterprise SaaS Earnings Trends",
        url="https://example.com/saas-earnings",
        content=(
            "Enterprise subscription renewal rates have driven strong fiscal year "
            "revenue guidance for many SaaS companies this quarter."
        ),
    ),
    SearchResult(
        title="Subscription Renewal Momentum Report",
        url="https://example.com/subscription-renewal-report",
        content=(
            "Analysts note subscription renewal momentum across regional markets as "
            "a key driver of enterprise revenue growth."
        ),
    ),
    SearchResult(
        title="Fiscal Year 2024 Outlook",
        url="https://example.com/fiscal-year-outlook",
        content=(
            "Fiscal year revenue guidance from major enterprise vendors points to "
            "continued subscription renewal strength."
        ),
    ),
]

IRRELEVANT_WEB_RESULTS = [
    SearchResult(
        title="Best Pasta Recipes for Weeknight Dinners",
        url="https://example.com/pasta",
        content="These pasta recipes are quick, easy, and perfect for a weeknight dinner with simple ingredients.",
    ),
    SearchResult(
        title="Local Football Team Wins Championship",
        url="https://example.com/football",
        content="The local football team celebrated a thrilling championship win after a dramatic overtime victory.",
    ),
    SearchResult(
        title="Best Hiking Trails in the Pacific Northwest",
        url="https://example.com/hiking",
        content="The Pacific Northwest offers stunning hiking trails through old-growth forests and waterfalls.",
    ),
]

WEB_RESULTS = RELEVANT_WEB_RESULTS + IRRELEVANT_WEB_RESULTS
RELEVANT_URLS = {r.url for r in RELEVANT_WEB_RESULTS}


class SpyEmbeddings:
    """Wraps a real (fake) embeddings object and records every text it's asked to embed."""

    def __init__(self, inner):
        self._inner = inner
        self.embedded_texts: list[str] = []

    def embed_documents(self, texts):
        self.embedded_texts.extend(texts)
        return self._inner.embed_documents(texts)

    def embed_query(self, text):
        return self._inner.embed_query(text)


class FakeStructuredLLM:
    def invoke(self, prompt):
        return AnswerWithCitations(
            answer="Enterprise subscription renewal momentum drove fiscal year guidance [1].",
            citations=[
                Citation(index=1, url="https://example.com/saas-earnings", title="Enterprise SaaS Earnings Trends")
            ],
        )


# --- 1. real YAKE extraction + standalone_query synthesis -----------------------------------


def test_extracts_real_keywords_from_document_content_alone():
    state = {"extracted_content": DOCUMENT_TEXT}

    result = no_prompt_attachment_node(state)

    assert result["keywords"], "expected YAKE to produce at least one keyword from real document text"
    keywords_blob = " ".join(result["keywords"]).lower()
    # sensible, on-topic keywords -- not garbage/empty
    assert "fiscal year" in keywords_blob or "revenue guidance" in keywords_blob
    assert "subscription renewal" in keywords_blob or "enterprise subscription" in keywords_blob


def test_standalone_query_is_built_from_the_top_keywords_not_the_full_list():
    state = {"extracted_content": DOCUMENT_TEXT}

    result = no_prompt_attachment_node(state)

    assert len(result["keywords"]) > 5, "fixture should yield more keywords than the query uses, to prove truncation"
    assert result["standalone_query"] == " ".join(result["keywords"][:5])
    assert result["standalone_query"]
    # every word in the query traces back to a real extracted keyword, not
    # something fabricated
    for word in result["standalone_query"].split():
        assert any(word in keyword for keyword in result["keywords"])


def test_no_prompt_attachment_node_never_reads_state_prompt():
    """It must derive keywords/standalone_query from extracted_content
    ALONE -- there is no query on this flow (that's the entire premise of
    DPR §20.2's no-prompt branch). A state dict with no "prompt" key at all
    (as a real no-prompt attachment turn would have) must work fine.
    """
    state = {"extracted_content": DOCUMENT_TEXT}  # deliberately no "prompt" key

    result = no_prompt_attachment_node(state)

    assert result["standalone_query"]


# --- 2. empty/near-blank extraction edge case (DPR §18, unmitigated gap) --------------------


def test_empty_extracted_content_yields_no_keywords_and_an_honest_empty_query():
    state = {"extracted_content": ""}

    result = no_prompt_attachment_node(state)

    assert result == {"keywords": [], "standalone_query": ""}


def test_empty_standalone_query_is_not_swallowed_it_propagates_into_web_search_node(mocker):
    """Deterministic proof that nothing between this node and web_search_node
    papers over the empty query with a placeholder: web_search_node still
    calls search_service.search("") exactly as it would for any other turn.

    Updated by the Phase 9 central integration (DPR §20.6's unified
    web-search-failure rule): on a REAL no-prompt attachment turn (this
    state now includes "attachment", which every real turn always has --
    see app/graph/state.py), web_search_node no longer lets the exception
    propagate raw. It catches it and returns web_search_status="failed",
    the exact same outcome the prompt-present web_only/both flow produces
    on a search failure (both flows converge on this one node -- see its
    own docstring) -- proving this is genuinely one shared failure path,
    not two independently-worded ones.
    """
    search_spy = mocker.patch(
        "app.services.search_service.search",
        side_effect=SearchServiceError("Error 400: Query is missing."),
    )

    state = {
        "extracted_content": "",
        "attachment": {"filename": "scan.pdf", "content_type": "application/pdf", "data": b"fake"},
    }
    state.update(no_prompt_attachment_node(state))
    assert state["standalone_query"] == ""

    result = web_search_node(state)

    assert result == {"raw_results": [], "web_search_status": "failed"}
    search_spy.assert_called_once_with("")


@pytest.mark.live
def test_live_empty_query_really_does_fail_loudly_against_real_tavily():
    """Live-verified (this session): calling Tavily with an empty query
    string returns an immediate 400 "Query is missing" error, not an empty
    result set. This is the actual behavior DPR §18 flags as an unmitigated
    gap -- proven here against the real API, not assumed. Opt-in only
    (`pytest -m live`); requires a real TAVILY_API_KEY.

    Updated by the Phase 9 central integration: on a real attachment turn,
    web_search_node now converts this real failure into
    web_search_status="failed" (DPR §20.6's unified rule) instead of
    letting it propagate -- see the mocked version of this test above for
    the full reasoning.
    """
    from app.config import get_settings

    if not get_settings().TAVILY_API_KEY:
        pytest.skip("requires a real TAVILY_API_KEY")

    state = {
        "extracted_content": "",
        "attachment": {"filename": "scan.pdf", "content_type": "application/pdf", "data": b"fake"},
    }
    state.update(no_prompt_attachment_node(state))
    assert state["standalone_query"] == ""

    result = web_search_node(state)

    assert result == {"raw_results": [], "web_search_status": "failed"}


# --- 3. the document-never-cited guarantee, proven end-to-end -------------------------------


def test_no_prompt_flow_never_chunks_embeds_or_cites_the_document_content(mocker):
    from langchain_core.embeddings import DeterministicFakeEmbedding

    state = {"extracted_content": DOCUMENT_TEXT, "session_id": "sess-e2e", "turn_id": "turn-1", "gemini_only": True}

    # Step 1: this workstream's own node.
    state.update(no_prompt_attachment_node(state))
    assert state["standalone_query"]

    # Step 2-5: the existing, UNMODIFIED chain -- exactly as it runs for any
    # normal text turn, just fed this node's output instead of a
    # query-contextualization result.
    mocker.patch("app.services.search_service.search", return_value=WEB_RESULTS)
    state.update(web_search_node(state))

    state.update(rank_filter_node(state))
    assert {r.url for r in state["filtered_results"]} == RELEVANT_URLS

    spy = SpyEmbeddings(DeterministicFakeEmbedding(size=32))
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=spy)
    state.update(chunk_embed_retrieve_node(state))

    mocker.patch("app.services.llm_service._build_llm", return_value=FakeStructuredLLM())
    state.update(generate_node(state))

    # --- the actual guarantee: nothing document-derived reached embedding,
    # retrieval, or the final answer/citations, even though the document
    # was fully analyzed (above) to produce the search keywords. ---
    assert state["chunks"], "expected at least one chunk from the mocked web results"
    assert state["retrieved_chunks"], "expected at least one retrieved chunk"

    embedded_blob = " ".join(spy.embedded_texts).lower()
    assert DOC_MARKER not in embedded_blob
    assert DOC_ONLY_PHRASE not in embedded_blob

    for chunk in state["chunks"]:
        assert chunk.url in RELEVANT_URLS
        assert DOC_MARKER not in chunk.text.lower()
        assert DOC_ONLY_PHRASE not in chunk.text.lower()

    for chunk in state["retrieved_chunks"]:
        assert chunk.url in RELEVANT_URLS

    assert DOC_MARKER not in state["answer"].lower()
    assert DOC_ONLY_PHRASE not in state["answer"].lower()
    for citation in state["citations"]:
        assert citation.url in RELEVANT_URLS
