"""citation_assembly_node's snippet resolution (Phase 9 gap closure, DPR
§20.1): a document-sourced citation (attachment:// scheme) gets the real
retrieved chunk text as `snippet`, since its `url` isn't a real, navigable
link; a real web citation gets `snippet=None`, since it already has a
working url and needs nothing extra.

Deliberately a direct node-level unit test, not routed through the full
graph's embedding/ranking (test_pipeline_integration.py already covers the
end-to-end doc_only/both paths) -- this isolates the resolution logic
itself from retrieval-order non-determinism.
"""

from app.graph.nodes import citation_assembly_node
from app.schemas import Citation
from app.services.embedding_service import RetrievedChunk


def test_document_sourced_citation_gets_the_real_chunk_text_as_snippet():
    state = {
        "answer": "Notice period is 30 days [1].",
        "citations": [Citation(index=1, url="ignored-by-resolution", title="ignored-by-resolution")],
        "retrieved_chunks": [
            RetrievedChunk(
                text="Section 7: Either party may terminate with 30 days written notice.",
                url="attachment://report.pdf",
                title="report.pdf",
            )
        ],
    }

    result = citation_assembly_node(state)

    citation = result["citations"][0]
    assert citation.url == "attachment://report.pdf"
    assert citation.snippet == "Section 7: Either party may terminate with 30 days written notice."


def test_web_citation_gets_no_snippet():
    state = {
        "answer": "Standard notice is 30 to 90 days [1].",
        "citations": [Citation(index=1, url="ignored-by-resolution", title="ignored-by-resolution")],
        "retrieved_chunks": [
            RetrievedChunk(
                text="Standard termination clauses typically require 30 to 90 days written notice.",
                url="https://example.com/termination-clauses",
                title="Termination clauses",
            )
        ],
    }

    result = citation_assembly_node(state)

    citation = result["citations"][0]
    assert citation.url == "https://example.com/termination-clauses"
    assert citation.snippet is None


def test_mixed_document_and_web_citations_each_get_their_own_correct_snippet():
    state = {
        "answer": "Doc says 30 days [1]; the web says 30 to 90 [2].",
        "citations": [
            Citation(index=1, url="ignored", title="ignored"),
            Citation(index=2, url="ignored", title="ignored"),
        ],
        "retrieved_chunks": [
            RetrievedChunk(text="Document notice clause text.", url="attachment://handbook.pdf", title="handbook.pdf"),
            RetrievedChunk(
                text="Web notice clause text.", url="https://example.com/termination", title="Termination"
            ),
        ],
    }

    result = citation_assembly_node(state)

    by_url = {c.url: c for c in result["citations"]}
    assert by_url["attachment://handbook.pdf"].snippet == "Document notice clause text."
    assert by_url["https://example.com/termination"].snippet is None


def test_out_of_range_cited_index_is_kept_as_is_not_guessed_and_has_no_snippet():
    """The dedupe/remap step downstream renumbers this to index=1 (the only
    surviving citation) -- that's pre-existing, unrelated behavior (see
    test_citation_dedup.py); what this test actually guards is that an
    unresolved citation's url/title are left untouched (never guessed at)
    and never picks up a snippet it has no real chunk to source from.
    """
    state = {
        "answer": "Something [9].",
        "citations": [Citation(index=9, url="https://model-hallucinated.example", title="Hallucinated")],
        "retrieved_chunks": [
            RetrievedChunk(text="Only one real chunk.", url="https://example.com/real", title="Real")
        ],
    }

    result = citation_assembly_node(state)

    citation = result["citations"][0]
    assert citation.url == "https://model-hallucinated.example"
    assert citation.title == "Hallucinated"
    assert citation.snippet is None
