import chromadb
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.services.embedding_service import _read_local_model_from_disk as _REAL_LOCAL_READER  # captured before the conftest guard patches it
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


# --- the embedding provider chain: Gemini, then the local bge-small model ---
# Hard rule: a turn's chunks and query are embedded by the SAME model. A
# provider failing at any point means the whole turn is re-embedded by the next.


class _FailingEmbeddings(DeterministicFakeEmbedding):
    """Embeds normally, except the step named in `fail_on` raises."""

    fail_on: str = "documents"

    def embed_documents(self, texts):
        if self.fail_on == "documents":
            raise RuntimeError("gemini down")
        return super().embed_documents(texts)

    def embed_query(self, text):
        if self.fail_on == "query":
            raise RuntimeError("gemini down")
        return super().embed_query(text)


class _SpyLocal(DeterministicFakeEmbedding):
    documents_calls: list = []
    query_calls: list = []

    def embed_documents(self, texts):
        self.documents_calls.append(len(texts))
        return super().embed_documents(texts)

    def embed_query(self, text):
        self.query_calls.append(text)
        return super().embed_query(text)


def _results():
    return [
        SearchResult(title="Quantum", url="https://example.com/quantum", content="Quantum computing is powerful. " * 30),
        SearchResult(title="Cats", url="https://example.com/cats", content="Cats are popular pets worldwide. " * 30),
    ]


def _chain(mocker, gemini, local):
    from app.services import embedding_service

    mocker.patch.object(embedding_service, "_build_embeddings", return_value=gemini)
    return mocker.patch.object(embedding_service, "_build_local_embeddings", return_value=local)


def test_gemini_serves_the_turn_and_the_local_model_is_never_built(mocker):
    client = chromadb.EphemeralClient()
    build_local = _chain(mocker, DeterministicFakeEmbedding(size=768), _SpyLocal(size=384))

    result = embed_and_retrieve("What is quantum computing?", _results(), client=client)

    assert result.retrieved_chunks
    build_local.assert_not_called()
    assert client.count_collections() == 0


def test_a_gemini_failure_on_the_chunks_moves_the_whole_turn_to_the_local_model(mocker):
    client = chromadb.EphemeralClient()
    local = _SpyLocal(size=384, documents_calls=[], query_calls=[])
    _chain(mocker, _FailingEmbeddings(size=768, fail_on="documents"), local)

    result = embed_and_retrieve("What is quantum computing?", _results(), client=client)

    assert result.retrieved_chunks
    assert local.documents_calls == [len(result.chunks)]  # every chunk, by the local model
    assert local.query_calls == ["What is quantum computing?"]  # and the query, by the SAME model
    assert client.count_collections() == 0


def test_a_gemini_failure_on_the_query_re_embeds_every_chunk_locally_too(mocker):
    """Gemini already embedded the chunks when the query call failed; those
    vectors are thrown away, not mixed with a local query vector. The two
    models' dimensions differ (768 vs 384), so reusing the collection would
    fail outright -- each provider gets a fresh one."""
    client = chromadb.EphemeralClient()
    local = _SpyLocal(size=384, documents_calls=[], query_calls=[])
    _chain(mocker, _FailingEmbeddings(size=768, fail_on="query"), local)

    result = embed_and_retrieve("What is quantum computing?", _results(), client=client)

    assert result.retrieved_chunks
    assert local.documents_calls == [len(result.chunks)]
    assert len(local.query_calls) == 1
    assert client.count_collections() == 0  # both providers' collections dropped


def test_every_provider_failing_drops_every_collection(mocker):
    from app.services import embedding_service

    client = chromadb.EphemeralClient()
    mocker.patch.object(embedding_service, "_build_embeddings", return_value=_FailingEmbeddings(size=768))
    mocker.patch.object(embedding_service, "_build_local_embeddings", return_value=_FailingEmbeddings(size=384))

    with pytest.raises(embedding_service.EmbeddingUnavailable):
        embed_and_retrieve("What is quantum computing?", _results(), client=client)

    assert client.count_collections() == 0


def test_the_serving_provider_is_logged_and_traced(mocker):
    from app.services import embedding_service

    record = mocker.spy(embedding_service, "_log_embedding_provider")
    _chain(mocker, _FailingEmbeddings(size=768), _SpyLocal(size=384, documents_calls=[], query_calls=[]))

    result = embed_and_retrieve("What is quantum computing?", _results(), client=chromadb.EphemeralClient(), turn_id="t-1")

    record.assert_called_once_with("local-bge-small", "t-1", len(result.chunks) + 1)


# --- the local model itself: bge-small via plain transformers, read from disk on first use ---


class _FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        import torch

        self.calls.append((list(texts), kwargs))
        return {"input_ids": torch.zeros((len(texts), 4), dtype=torch.long)}


class _FakeModel:
    """[CLS] position = (3, 4, 0); every other position = (9, 9, 9), so any
    pooling other than [CLS] would show up in the output."""

    def __call__(self, input_ids):
        import types

        import torch

        hidden = torch.full((input_ids.shape[0], input_ids.shape[1], 3), 9.0)
        hidden[:, 0] = torch.tensor([3.0, 4.0, 0.0])
        return types.SimpleNamespace(last_hidden_state=hidden)


def _fake_reader(mocker, delay: float = 0.0):
    import time

    from app.services import embedding_service

    tokenizer = _FakeTokenizer()

    def read():
        time.sleep(delay)
        return tokenizer, _FakeModel()

    return mocker.patch.object(embedding_service, "_read_local_model_from_disk", side_effect=read), tokenizer


def test_the_local_model_is_not_read_until_first_used_and_then_only_once(mocker):
    from app.services import embedding_service

    reader, _ = _fake_reader(mocker)
    local = embedding_service._build_local_embeddings(3)
    reader.assert_not_called()  # building the embedder costs nothing

    local.embed_documents(["a", "b"])
    local.embed_query("q")
    embedding_service._build_local_embeddings(1).embed_query("again")

    reader.assert_called_once()  # read on first use, then cached for the process


def test_a_turn_gemini_serves_never_reads_the_local_model(mocker):
    from app.services import embedding_service

    reader, _ = _fake_reader(mocker)
    mocker.patch.object(embedding_service, "_build_embeddings", return_value=DeterministicFakeEmbedding(size=768))

    embed_and_retrieve("What is quantum computing?", _results(), client=chromadb.EphemeralClient())

    reader.assert_not_called()


def test_a_turn_gemini_cannot_serve_reads_the_local_model_and_is_answered_by_it(mocker):
    from app.services import embedding_service

    reader, tokenizer = _fake_reader(mocker)
    mocker.patch.object(embedding_service, "_build_embeddings", return_value=_FailingEmbeddings(size=768))

    result = embed_and_retrieve("What is quantum computing?", _results(), client=chromadb.EphemeralClient())

    assert result.retrieved_chunks
    reader.assert_called_once()
    embedded = [text for texts, _ in tokenizer.calls for text in texts]
    assert len(embedded) == len(result.chunks) + 1  # every chunk plus the query, all by the local model


def test_concurrent_first_uses_read_the_model_only_once(mocker):
    from concurrent.futures import ThreadPoolExecutor

    from app.services import embedding_service

    reader, _ = _fake_reader(mocker, delay=0.05)

    with ThreadPoolExecutor(max_workers=8) as pool:
        loaded = list(pool.map(lambda _: embedding_service._load_local_model(), range(8)))

    reader.assert_called_once()
    assert all(model is loaded[0] for model in loaded)


def test_the_reader_loads_bge_small_from_local_files_only_in_eval_mode(mocker):
    tokenizer_load = mocker.patch("transformers.AutoTokenizer.from_pretrained")
    model_load = mocker.patch("transformers.AutoModel.from_pretrained")

    tokenizer, model = _REAL_LOCAL_READER()

    tokenizer_load.assert_called_once_with("BAAI/bge-small-en-v1.5", local_files_only=True)  # never downloads at request time
    model_load.assert_called_once_with("BAAI/bge-small-en-v1.5", local_files_only=True)
    model.eval.assert_called_once()
    assert tokenizer is tokenizer_load.return_value


def test_local_vectors_are_the_normalized_cls_token_and_only_the_query_gets_bge_prefix(mocker):
    from app.services import embedding_service

    _, tokenizer = _fake_reader(mocker)
    local = embedding_service._LocalEmbeddings()

    documents = local.embed_documents(["passage one", "passage two"])
    query = local.embed_query("what is x?")

    assert documents == [pytest.approx([0.6, 0.8, 0.0])] * 2  # (3, 4, 0) normalized: [CLS] pooling, unit length
    assert query == pytest.approx([0.6, 0.8, 0.0])
    (doc_texts, doc_kwargs), (query_texts, _) = tokenizer.calls
    assert doc_texts == ["passage one", "passage two"]
    assert query_texts == ["Represent this sentence for searching relevant passages: what is x?"]
    assert doc_kwargs["truncation"] is True and doc_kwargs["max_length"] == 512


def test_local_encoding_runs_in_batches_of_32(mocker):
    from app.services import embedding_service

    _, tokenizer = _fake_reader(mocker)

    vectors = embedding_service._LocalEmbeddings().embed_documents([f"text {i}" for i in range(70)])

    assert [len(texts) for texts, _ in tokenizer.calls] == [32, 32, 6]
    assert len(vectors) == 70


def test_importing_the_app_does_not_load_torch():
    """Why bge-small is read through plain transformers on first use rather
    than via sentence-transformers: just having that package installed made
    langchain_text_splitters import it -- and torch -- at startup (measured
    2026-09-25: every process ~2.8s slower and ~405 MB larger). Fresh process,
    so nothing this test session already imported can hide a regression.
    (transformers' own top-level module IS imported at startup, by
    langchain_text_splitters, and was before this change -- it's lazy and
    doesn't pull in torch.)"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = "import sys, app.main; print(sorted(m for m in ('torch', 'sentence_transformers') if m in sys.modules))"
    env = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"}  # no network fetch at import
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent,
        env=env, capture_output=True, text=True, timeout=180,
    )

    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == "[]"


# --- what the USER sees when Gemini and the local model both fail ---
# Never a vague catch-all: a spent Gemini quota keeps its specific message
# (with the reset time); any other double failure is an honest "temporarily
# unavailable". Driven through the real embed_and_retrieve, the real SSE
# error path, and the real /chat route.

OUTAGE_MESSAGE = "The search service is temporarily unavailable. Please send your message again in a few minutes."


def _double_failure(mocker, gemini_error):
    from app.services import embedding_service

    class _Failing(DeterministicFakeEmbedding):
        def embed_documents(self, texts):
            raise gemini_error

    mocker.patch.object(embedding_service, "_build_embeddings", return_value=_Failing(size=768))
    mocker.patch.object(embedding_service, "_read_local_model_from_disk", side_effect=OSError("bge-small not on disk"))


def _spent_gemini_quota():
    from app.core.rate_limiter import EMBEDDING_LIMIT_MESSAGE, DailyQuotaExceeded

    return DailyQuotaExceeded("embedding", 5000, 3 * 3600, message_template=EMBEDDING_LIMIT_MESSAGE)


def _run_the_embedding_step():
    embed_and_retrieve("What is quantum computing?", _results(), client=chromadb.EphemeralClient())


def test_gemini_outage_plus_a_broken_local_model_raises_the_plain_unavailable_error(mocker):
    from app.services.embedding_service import EmbeddingUnavailable

    _double_failure(mocker, RuntimeError("503 UNAVAILABLE"))

    with pytest.raises(EmbeddingUnavailable) as excinfo:
        _run_the_embedding_step()

    assert excinfo.value.user_message == OUTAGE_MESSAGE
    assert isinstance(excinfo.value.__cause__, OSError)  # the real cause stays attached for the server log


def test_spent_gemini_quota_plus_a_broken_local_model_keeps_the_quota_message(mocker):
    from app.core.rate_limiter import DailyQuotaExceeded

    _double_failure(mocker, _spent_gemini_quota())

    with pytest.raises(DailyQuotaExceeded) as excinfo:
        _run_the_embedding_step()

    assert excinfo.value.user_message.startswith("The search service has reached its daily limit. Please try again after it resets in about ")


def _stream_error(mocker):
    import asyncio

    from app.core.streaming import stream_chat_turn
    from app.schemas import ChatRequest
    from tests.test_streaming import _parse_sse

    mocker.patch("app.memory.chat_log.ensure_session", return_value="s")
    mocker.patch("app.memory.chat_log.delete_session_if_empty")

    class _Graph:
        async def astream(self, *args, **kwargs):
            _run_the_embedding_step()
            yield  # pragma: no cover

    mocker.patch("app.core.streaming.get_graph", return_value=_Graph())

    async def collect():
        return [chunk async for chunk in stream_chat_turn(ChatRequest(message="hi"))]

    return _parse_sse(asyncio.run(collect()))[-1]


def test_the_chat_stream_shows_the_user_the_outage_message(mocker):
    _double_failure(mocker, RuntimeError("503 UNAVAILABLE"))

    event, data = _stream_error(mocker)

    assert event == "error"
    assert data == {"code": "search_unavailable", "message": OUTAGE_MESSAGE}


def test_the_chat_stream_shows_the_user_the_quota_message(mocker):
    _double_failure(mocker, _spent_gemini_quota())

    event, data = _stream_error(mocker)

    assert event == "error"
    assert data["code"] == "daily_quota_exhausted"
    assert data["message"].startswith("The search service has reached its daily limit.")


def test_the_chat_route_answers_503_with_the_outage_message(mocker):
    from fastapi.testclient import TestClient

    from app.main import app

    _double_failure(mocker, RuntimeError("503 UNAVAILABLE"))
    mocker.patch("app.memory.chat_log.ensure_session", return_value="s")
    mocker.patch("app.memory.chat_log.delete_session_if_empty")

    async def run(*_args, **_kwargs):
        _run_the_embedding_step()

    mocker.patch("app.core.concurrency.run", side_effect=run)

    response = TestClient(app).post("/chat", json={"message": "hi"})

    assert response.status_code == 503
    assert response.json() == {"code": "search_unavailable", "detail": OUTAGE_MESSAGE}
