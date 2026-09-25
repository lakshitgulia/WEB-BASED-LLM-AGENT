import logging
import threading
import uuid
from dataclasses import dataclass

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.core.rate_limiter import DailyQuotaExceeded
from app.core.retry import gemini_retry
from app.services.gemini_key_pool import get_embedding_key_pool
from app.services.search_service import SearchResult
from app.services.text_utils import tokenize

CHUNK_SIZE = 650
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
TOP_K = 6

# Last-resort embedder when every Gemini key fails: runs on CPU in-process, no
# network, no key, no quota. Must already be on disk (never downloaded mid-request).
LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# From bge's model card: prefix short retrieval queries (not the passages).
_BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "

logger = logging.getLogger(__name__)


class EmbeddingUnavailable(Exception):
    """Every embedding provider failed for a turn, and not because Gemini's
    daily quota is spent (that keeps its own DailyQuotaExceeded message, with
    the reset time) -- an outage or a broken local model. Carries a plain,
    honest message for the user; the real causes are in the server log.
    """

    user_message = "The search service is temporarily unavailable. Please send your message again in a few minutes."

    def __init__(self):
        super().__init__(self.user_message)


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    url: str
    title: str
    published_date: str | None = None  # the source's, when Tavily gave one


@dataclass(frozen=True)
class ChunkEmbedRetrieveResult:
    chunks: list[RetrievedChunk]  # every chunk kept after truncation + ceiling
    retrieved_chunks: list[RetrievedChunk]  # the top-k similarity hits for the query


class _PooledEmbeddings(Embeddings):
    """Gemini embeddings whose key is chosen per call by the embedding key
    pool, which charges each embedded text to that key's daily budget and,
    on a real daily-quota 429, moves to the next key within the same call —
    the embedding counterpart of llm_client._PooledStructuredLLM. Only when
    every key is spent does it raise DailyQuotaExceeded, which nothing retries.
    """

    def __init__(self):
        self._clients = {}  # api_key -> client, built lazily

    def _client_for(self, api_key: str) -> GoogleGenerativeAIEmbeddings:
        if api_key not in self._clients:
            self._clients[api_key] = GoogleGenerativeAIEmbeddings(
                model=EMBEDDING_MODEL,
                google_api_key=api_key,
                output_dimensionality=EMBEDDING_DIMENSIONS,
            )
        return self._clients[api_key]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return get_embedding_key_pool().call(lambda key: self._client_for(key).embed_documents(texts), cost=len(texts)).value

    def embed_query(self, text: str) -> list[float]:
        return get_embedding_key_pool().call(lambda key: self._client_for(key).embed_query(text)).value


def _build_embeddings(text_count: int) -> Embeddings:
    """Rate-limited here, not in embed_and_retrieve: a caller that injects
    a fake `embeddings` for testing never reaches this function, so it
    never touches the quota gate either — no real quota is at risk then.

    Charges one slot per text the returned client will embed: Google counts
    the per-minute embed quota per TEXT, not per request (verified live
    2026-09-24 — two single requests of 60 texts each, back to back, 429'd
    on the second). One slot per turn let a quick follow-up question blow
    straight through the limit.
    """
    from app.core import rate_limiter

    settings = get_settings()
    rate_limiter.acquire_slot("embedding", settings.EMBED_QUOTA_PER_MINUTE, cost=text_count)
    return _PooledEmbeddings()


_local_model_lock = threading.Lock()
_local_model = None


_LOCAL_BATCH_SIZE = 32
_LOCAL_MAX_TOKENS = 512  # bge-small's own limit


def _read_local_model_from_disk():
    """(tokenizer, model) for bge-small via plain transformers — deliberately
    not sentence-transformers: merely having that package installed makes
    langchain_text_splitters import it, and torch with it, at app startup
    (measured 2026-09-25: +405 MB and +2.8s on every process). transformers
    and torch are imported here, on first use only. local_files_only: a
    request must never trigger a download (Docker image, or the README step).
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(LOCAL_EMBEDDING_MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(LOCAL_EMBEDDING_MODEL, local_files_only=True)
    model.eval()
    return tokenizer, model


def _load_local_model():
    """Loaded once per process, the first time Gemini fails (double-checked
    lock, like the Chroma client below)."""
    global _local_model
    if _local_model is None:
        with _local_model_lock:
            if _local_model is None:
                _local_model = _read_local_model_from_disk()
    return _local_model


def _local_encode(texts: list[str]) -> list[list[float]]:
    import torch

    tokenizer, model = _load_local_model()
    vectors: list[list[float]] = []
    with torch.inference_mode():
        for start in range(0, len(texts), _LOCAL_BATCH_SIZE):
            batch = tokenizer(
                texts[start : start + _LOCAL_BATCH_SIZE],
                padding=True, truncation=True, max_length=_LOCAL_MAX_TOKENS, return_tensors="pt",
            )
            cls = model(**batch).last_hidden_state[:, 0]  # bge pools on the [CLS] token
            vectors.extend(torch.nn.functional.normalize(cls, dim=-1).tolist())
    return vectors


class _LocalEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _local_encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return _local_encode([_BGE_QUERY_PROMPT + text])[0]


def _build_local_embeddings(_text_count: int) -> Embeddings:
    return _LocalEmbeddings()


_chroma_client_lock = threading.Lock()
_chroma_client: chromadb.ClientAPI | None = None


def _default_chroma_client() -> chromadb.ClientAPI:
    """A single shared ephemeral client, constructed exactly once.

    Constructing a fresh chromadb.EphemeralClient() per request is not
    safe under real concurrency — Chroma's tenant validation on first init
    races when multiple requests build one at the same time (caught by
    test_batch_endpoint.py's concurrency test: the first concurrent batch
    reliably raised "Could not connect to tenant default_tenant").
    functools.lru_cache alone doesn't fix this — it doesn't guarantee the
    wrapped function runs only once when several threads call it before
    the cache is populated — so this uses an explicit double-checked lock
    for genuine single-flight initialization. Collections are already
    namespaced per session+turn, so sharing the client across requests
    doesn't reintroduce any cross-session mixing.
    """
    global _chroma_client
    if _chroma_client is None:
        with _chroma_client_lock:
            if _chroma_client is None:
                _chroma_client = chromadb.EphemeralClient()
    return _chroma_client


@gemini_retry
def _add_documents_with_retry(vector_store: Chroma, documents: list[Document]) -> None:
    """Embed + store the chunks, with retry: waits the server's exact
    retryDelay on a 429, normal exponential backoff for other transient
    errors.
    """
    vector_store.add_documents(documents)


def _to_retrieved_chunk(doc: Document) -> RetrievedChunk:
    return RetrievedChunk(
        text=doc.page_content,
        url=doc.metadata.get("url", ""),
        title=doc.metadata.get("title", ""),
        published_date=doc.metadata.get("published_date"),
    )


def chunk_results(results: list[SearchResult], max_source_chars: int | None = None) -> list[Document]:
    """Split surviving results into chunks, truncating each result's content
    first. A single "raw_content" result can be an entire article (a full
    Wikipedia page is 250k+ chars) — without truncating before chunking, one
    such result alone can produce hundreds of chunks.
    """
    limit = max_source_chars if max_source_chars is not None else get_settings().EMBEDDING_MAX_SOURCE_CHARS

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    documents: list[Document] = []
    for result in results:
        truncated_content = result.content[:limit]
        for chunk_text in splitter.split_text(truncated_content):
            metadata = {"url": result.url, "title": result.title}
            if result.published_date:  # Chroma rejects None metadata values
                metadata["published_date"] = result.published_date
            documents.append(Document(page_content=chunk_text, metadata=metadata))
    return documents


def select_top_chunks(documents: list[Document], keywords: list[str], ceiling: int) -> list[Document]:
    """Trim to at most `ceiling` chunks, keeping the ones most likely to
    matter for the query rather than just the first N in result order.

    Ranked by BM25 keyword overlap against the query's extracted keywords —
    the same, already-proven technique used to rank search results
    (ranking_service), so a chunk that's actually about the query survives
    even if it came from a source late in the results list. Falls back to an
    even round-robin spread across sources only when there are no keywords
    to rank by at all (mirrors ranking_service's own "no signal" fallback).
    """
    if len(documents) <= ceiling:
        return documents

    if not keywords:
        return _evenly_sample_by_source(documents, ceiling)

    corpus = [tokenize(doc.page_content) for doc in documents]
    bm25 = BM25Okapi(corpus)
    query_tokens = tokenize(" ".join(keywords))
    scores = bm25.get_scores(query_tokens)

    ranked = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, _score in ranked[:ceiling]]


def _evenly_sample_by_source(documents: list[Document], ceiling: int) -> list[Document]:
    by_source: dict[str, list[Document]] = {}
    for doc in documents:
        by_source.setdefault(doc.metadata.get("url", ""), []).append(doc)

    selected: list[Document] = []
    round_index = 0
    sources = list(by_source.values())
    while len(selected) < ceiling and any(round_index < len(group) for group in sources):
        for group in sources:
            if round_index < len(group):
                selected.append(group[round_index])
                if len(selected) == ceiling:
                    break
        round_index += 1
    return selected


def embed_and_retrieve(
    query: str,
    results: list[SearchResult],
    keywords: list[str] | None = None,
    k: int = TOP_K,
    embeddings=None,
    client=None,
    session_id: str | None = None,
    turn_id: str | None = None,
) -> ChunkEmbedRetrieveResult:
    """Chunk + embed surviving results into a scratch Chroma collection,
    similarity-search the query against it, then always drop the collection
    — this vector store is per-request scratch space, never a durable index.

    The collection is namespaced by session_id + turn_id so it's traceable
    per-session (DPR §5) even though it's still dropped after this call —
    no cross-turn reuse yet, per the standing Phase 2 decision.

    Provider chain: Gemini (every key), then the local bge-small model. The
    chunks and the query of one turn are ALWAYS embedded by the same provider
    — vectors from two models are not comparable — so if a provider fails at
    any point (chunks or query), the whole turn is re-embedded from scratch by
    the next one, in a fresh collection (the two models' dimensions differ too).
    An injected `embeddings` (tests) is the only provider tried.
    """
    documents = chunk_results(results)
    documents = select_top_chunks(documents, keywords or [], get_settings().EMBEDDING_MAX_TOTAL_CHUNKS)
    if not documents:
        return ChunkEmbedRetrieveResult(chunks=[], retrieved_chunks=[])

    all_chunks = [_to_retrieved_chunk(doc) for doc in documents]

    client = client or _default_chroma_client()
    # Chroma collection names only allow [a-zA-Z0-9._-] — DPR §5 writes the
    # scope as "session_id:turn_id", but a colon is rejected outright, so a
    # hyphen carries the same session+turn traceability within that limit.
    collection_base = f"{session_id or 'no-session'}-{turn_id or uuid.uuid4().hex}"
    if embeddings is not None:
        providers = [("injected", lambda _count: embeddings)]
    else:
        providers = [("gemini", _build_embeddings), ("local-bge-small", _build_local_embeddings)]

    text_count = len(documents) + 1  # +1: the query, embedded by the same provider
    failures: list[Exception] = []
    for provider, build in providers:
        try:
            hits = _embed_and_search(query, documents, build(text_count), client, f"{collection_base}-{provider}", k)
        except Exception as exc:
            logger.warning(
                "Embedding provider %s failed for turn %s (%s); re-embedding the whole turn with the next provider, if any.",
                provider, turn_id, type(exc).__name__,
            )
            failures.append(exc)
            continue
        _log_embedding_provider(provider, turn_id, text_count)
        retrieved_chunks = [_to_retrieved_chunk(doc) for doc in hits]
        return ChunkEmbedRetrieveResult(chunks=all_chunks, retrieved_chunks=retrieved_chunks)
    if embeddings is not None:
        raise failures[0]  # a test's own embedder: its error, untouched
    # Every provider failed. Tell the user the truth: a spent Gemini quota keeps
    # its specific message (with when it resets); anything else is an outage.
    if isinstance(failures[0], DailyQuotaExceeded):
        raise failures[0]
    raise EmbeddingUnavailable() from failures[-1]


def _embed_and_search(query: str, documents: list[Document], embeddings: Embeddings, client, collection_name: str, k: int) -> list[Document]:
    vector_store = Chroma(client=client, collection_name=collection_name, embedding_function=embeddings)
    try:
        _add_documents_with_retry(vector_store, documents)
        return vector_store.similarity_search(query, k=min(k, len(documents)))
    finally:
        vector_store.delete_collection()


@traceable(name="embedding_provider", run_type="chain")
def _log_embedding_provider(provider: str, turn_id: str | None, text_count: int) -> str:
    """Which provider embedded this turn, in the server log and as its own
    small step in the LangSmith trace."""
    logger.info("Turn %s embedded by %s (%s texts).", turn_id, provider, text_count)
    return provider
