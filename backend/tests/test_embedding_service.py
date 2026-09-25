import chromadb
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.services.embedding_service import chunk_results, embed_and_retrieve, select_top_chunks
from app.services.search_service import SearchResult

LONG_CONTENT = (
    "Quantum computing applications span cryptography, chemistry simulation, "
    "and optimization. " * 20
)


def test_chunk_results_splits_long_content_and_keeps_metadata():
    results = [SearchResult(title="Long Article", url="https://example.com/long", content=LONG_CONTENT)]

    documents = chunk_results(results)

    assert len(documents) > 1
    for doc in documents:
        assert doc.metadata == {"url": "https://example.com/long", "title": "Long Article"}
        assert len(doc.page_content) <= 650 + 50  # splitter may slightly exceed on separator boundaries


def test_chunk_results_handles_multiple_results_independently():
    results = [
        SearchResult(title="A", url="https://a.example", content="Short content A."),
        SearchResult(title="B", url="https://b.example", content="Short content B."),
    ]

    documents = chunk_results(results)

    urls = {doc.metadata["url"] for doc in documents}
    assert urls == {"https://a.example", "https://b.example"}


def test_embed_and_retrieve_deletes_collection_after_success():
    client = chromadb.EphemeralClient()
    embeddings = DeterministicFakeEmbedding(size=32)
    results = [
        SearchResult(title="Quantum", url="https://example.com/quantum", content="Quantum computing is powerful."),
        SearchResult(title="Cats", url="https://example.com/cats", content="Cats are popular pets worldwide."),
    ]

    assert client.count_collections() == 0

    result = embed_and_retrieve("What is quantum computing?", results, embeddings=embeddings, client=client)

    # Proves the collection was actually created, populated, and queried
    # (not skipped) before being torn down.
    assert result.chunks
    assert result.retrieved_chunks
    assert client.count_collections() == 0


def test_embed_and_retrieve_deletes_collection_even_if_retrieval_fails(mocker):
    client = chromadb.EphemeralClient()
    embeddings = DeterministicFakeEmbedding(size=32)
    results = [SearchResult(title="Quantum", url="https://example.com/quantum", content="Quantum computing is powerful.")]

    mocker.patch(
        "langchain_chroma.Chroma.similarity_search",
        side_effect=RuntimeError("boom"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        embed_and_retrieve("query", results, embeddings=embeddings, client=client)

    assert client.count_collections() == 0


def test_embed_and_retrieve_returns_empty_for_no_results():
    client = chromadb.EphemeralClient()
    embeddings = DeterministicFakeEmbedding(size=32)

    result = embed_and_retrieve("query", [], embeddings=embeddings, client=client)

    assert result.chunks == []
    assert result.retrieved_chunks == []
    assert client.count_collections() == 0


# --- fix 1: truncate oversized source content before chunking ---


def test_chunk_results_truncates_oversized_content_before_chunking():
    # A real "raw_content" result can be an entire article (e.g. a full
    # Wikipedia page is 250k+ chars). Anything past the truncation limit
    # must never reach the splitter.
    marker = "MARKER_PAST_TRUNCATION_LIMIT"
    huge_content = ("A" * 10_000) + marker + ("B" * 5_000)
    results = [SearchResult(title="Huge Article", url="https://example.com/huge", content=huge_content)]

    documents = chunk_results(results, max_source_chars=1000)
    combined = "".join(doc.page_content for doc in documents)

    assert marker not in combined
    assert "B" not in combined
    assert set(combined) == {"A"}


def test_chunk_results_uses_configured_default_when_not_overridden():
    from app.config import get_settings

    default_limit = get_settings().EMBEDDING_MAX_SOURCE_CHARS
    marker = "MARKER_PAST_DEFAULT_LIMIT"
    huge_content = ("Q" * default_limit) + marker + ("Q" * 5000)
    results = [SearchResult(title="Huge", url="https://example.com/huge", content=huge_content)]

    documents = chunk_results(results)  # no override — must fall back to Settings
    combined = "".join(doc.page_content for doc in documents)

    assert marker not in combined


# --- fix 2: hard ceiling on total chunk count, keyword-relevance selection ---

RELEVANT_CHUNK_A = Document(
    page_content="Quantum computing enables breakthroughs in cryptography and chemistry simulation applications.",
    metadata={"url": "https://a.example", "title": "A"},
)
RELEVANT_CHUNK_B = Document(
    page_content="Quantum computing algorithms like Shor's algorithm factor large numbers efficiently for applications.",
    metadata={"url": "https://b.example", "title": "B"},
)
IRRELEVANT_CHUNKS = [
    Document(page_content="The recipe for banana bread requires flour sugar and ripe bananas.", metadata={"url": "https://c.example", "title": "C"}),
    Document(page_content="Football teams practice drills every week before the season starts.", metadata={"url": "https://d.example", "title": "D"}),
    Document(page_content="Hiking trails in the mountains offer scenic views for weekend visitors.", metadata={"url": "https://e.example", "title": "E"}),
    Document(page_content="Gardening tips help new gardeners grow healthy vegetables at home.", metadata={"url": "https://f.example", "title": "F"}),
]
KEYWORDS = ["quantum computing", "applications"]


def test_select_top_chunks_keeps_highest_keyword_overlap_when_over_ceiling():
    # 6 chunks in, ceiling of 2 — verified via BM25 that A and B score far
    # above the 4 unrelated chunks (~1.6-1.8 vs exactly 0), so they're what
    # should survive; the 4 irrelevant ones should be dropped.
    documents = [RELEVANT_CHUNK_A, *IRRELEVANT_CHUNKS[:2], RELEVANT_CHUNK_B, *IRRELEVANT_CHUNKS[2:]]

    selected = select_top_chunks(documents, KEYWORDS, ceiling=2)

    # Document isn't hashable, so compare membership/length rather than a set.
    assert len(selected) == 2
    assert RELEVANT_CHUNK_A in selected
    assert RELEVANT_CHUNK_B in selected


def test_select_top_chunks_is_a_noop_under_the_ceiling():
    documents = [RELEVANT_CHUNK_A, RELEVANT_CHUNK_B]
    assert select_top_chunks(documents, KEYWORDS, ceiling=10) == documents


def test_select_top_chunks_falls_back_to_even_sampling_without_keywords():
    # No keywords means no relevance signal to rank by — fall back to an
    # even spread across sources instead of just the first N in order
    # (which would silently favor whichever result happened to chunk first).
    documents = [
        Document(page_content=f"source A chunk {i}", metadata={"url": "https://a.example"}) for i in range(3)
    ] + [
        Document(page_content=f"source B chunk {i}", metadata={"url": "https://b.example"}) for i in range(3)
    ] + [
        Document(page_content=f"source C chunk {i}", metadata={"url": "https://c.example"}) for i in range(3)
    ]

    selected = select_top_chunks(documents, [], ceiling=3)

    assert len(selected) == 3
    assert {doc.metadata["url"] for doc in selected} == {"https://a.example", "https://b.example", "https://c.example"}


# --- fix 3: embedding calls are batched, not one-per-chunk ---


class SpyEmbeddings:
    def __init__(self, inner):
        self._inner = inner
        self.embed_documents_calls: list[int] = []  # records len(texts) per call

    def embed_documents(self, texts):
        self.embed_documents_calls.append(len(texts))
        return self._inner.embed_documents(texts)

    def embed_query(self, text):
        return self._inner.embed_query(text)


def test_embed_and_retrieve_makes_one_batched_embedding_call_not_one_per_chunk():
    client = chromadb.EphemeralClient()
    spy = SpyEmbeddings(DeterministicFakeEmbedding(size=32))

    # Simulate the real-world case that caused the quota failure: several
    # full-length article results, each producing many chunks.
    results = [
        SearchResult(
            title=f"Article {i}",
            url=f"https://example.com/article-{i}",
            content=(f"Quantum computing applications in area {i}. " * 300),
        )
        for i in range(5)
    ]

    result = embed_and_retrieve(
        "What are the main applications of quantum computing?",
        results,
        keywords=["quantum computing", "applications"],
        embeddings=spy,
        client=client,
    )

    # The ceiling caps total chunks at EMBEDDING_MAX_TOTAL_CHUNKS (default
    # 50), which comfortably fits the embeddings library's own per-request
    # batch limits (100 items / ~20k estimated tokens) — so this must be
    # exactly one call, not one call per chunk.
    assert len(result.chunks) <= 50
    assert spy.embed_documents_calls == [len(result.chunks)]


# --- the embedding limiter charges one slot per embedded text, not per turn ---
# Google counts the per-minute embed quota per TEXT (verified live 2026-09-24:
# two single 60-text requests back to back 429'd on the second), so one slot
# per turn let a quick follow-up blow straight through the limit.


def test_embed_and_retrieve_charges_the_limiter_one_slot_per_chunk_plus_the_query(mocker):
    client = chromadb.EphemeralClient()
    build = mocker.patch("app.services.embedding_service._build_embeddings", return_value=DeterministicFakeEmbedding(size=32))
    results = [
        SearchResult(title=f"Article {i}", url=f"https://example.com/{i}", content=f"Quantum topic {i}. " * 200)
        for i in range(3)
    ]

    result = embed_and_retrieve("What is quantum computing?", results, keywords=["quantum"], client=client)

    build.assert_called_once_with(len(result.chunks) + 1)


def test_build_embeddings_passes_its_text_count_to_the_limiter_as_cost(mocker):
    from app.services import embedding_service

    acquire = mocker.patch("app.core.rate_limiter.acquire_slot")
    mocker.patch("app.services.embedding_service.GoogleGenerativeAIEmbeddings")

    embedding_service._build_embeddings(51)

    assert acquire.call_args.kwargs["cost"] == 51


# --- publish dates travel from the search result to the retrieved chunk ---


def test_chunks_carry_their_sources_publish_date_and_undated_ones_carry_none():
    documents = chunk_results([
        SearchResult(title="New", url="https://new.example", content="Fresh news. " * 5, published_date="2026-09-24"),
        SearchResult(title="Old", url="https://old.example", content="Old news. " * 5),
    ])

    by_url = {doc.metadata["url"]: doc.metadata for doc in documents}
    assert by_url["https://new.example"]["published_date"] == "2026-09-24"
    assert "published_date" not in by_url["https://old.example"]  # Chroma rejects None metadata values


def test_retrieved_chunks_carry_the_publish_date_through_the_vector_store():
    results = [
        SearchResult(title="New", url="https://new.example", content="Quantum computing news. " * 10, published_date="2026-09-24"),
        SearchResult(title="Old", url="https://old.example", content="Quantum computing history. " * 10),
    ]

    result = embed_and_retrieve("quantum computing", results, embeddings=DeterministicFakeEmbedding(size=32), client=chromadb.EphemeralClient())

    dates = {chunk.url: chunk.published_date for chunk in result.retrieved_chunks}
    assert dates["https://new.example"] == "2026-09-24"
    assert dates["https://old.example"] is None
