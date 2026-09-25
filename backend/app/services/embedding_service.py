import threading
import uuid
from dataclasses import dataclass

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.core.retry import gemini_retry
from app.services.gemini_key_pool import get_embedding_key_pool
from app.services.search_service import SearchResult
from app.services.text_utils import tokenize

CHUNK_SIZE = 650
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
TOP_K = 6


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
    """
    documents = chunk_results(results)
    documents = select_top_chunks(documents, keywords or [], get_settings().EMBEDDING_MAX_TOTAL_CHUNKS)
    if not documents:
        return ChunkEmbedRetrieveResult(chunks=[], retrieved_chunks=[])

    all_chunks = [_to_retrieved_chunk(doc) for doc in documents]

    # +1: similarity_search below embeds the query too.
    embeddings = embeddings or _build_embeddings(len(documents) + 1)
    client = client or _default_chroma_client()
    # Chroma collection names only allow [a-zA-Z0-9._-] — DPR §5 writes the
    # scope as "session_id:turn_id", but a colon is rejected outright, so a
    # hyphen carries the same session+turn traceability within that limit.
    collection_name = f"{session_id or 'no-session'}-{turn_id or uuid.uuid4().hex}"

    vector_store = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )
    try:
        _add_documents_with_retry(vector_store, documents)
        hits = vector_store.similarity_search(query, k=min(k, len(documents)))
        retrieved_chunks = [_to_retrieved_chunk(doc) for doc in hits]
    finally:
        vector_store.delete_collection()

    return ChunkEmbedRetrieveResult(chunks=all_chunks, retrieved_chunks=retrieved_chunks)
