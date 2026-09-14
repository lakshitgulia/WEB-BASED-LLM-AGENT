from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # External API keys — optional at startup; required only when the
    # corresponding service is actually called.
    GOOGLE_API_KEY: Optional[str] = None
    TAVILY_API_KEY: Optional[str] = None
    LANGCHAIN_API_KEY: Optional[str] = None

    # LangSmith tracing
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_PROJECT: str = "web-grounded-rag-assistant"

    # Persistence
    DATABASE_URL: str = "sqlite:///./app.db"
    REDIS_URL: str = "redis://localhost:6379/0"

    # Fraction of the batch's top BM25 score a search result must reach to
    # survive ranking/filtering (relative, not absolute — raw BM25 magnitude
    # depends on corpus size and isn't comparable across queries).
    RANKING_RELEVANCE_THRESHOLD_RATIO: float = 0.2

    # Max characters of a single search result's content used before chunking.
    # A "raw_content" result can be an entire article (a full Wikipedia page
    # is 250k+ chars) — without this, one such result alone can produce
    # hundreds of chunks and blow the embedding API's rate quota in one query.
    EMBEDDING_MAX_SOURCE_CHARS: int = 4000

    # Hard ceiling on total chunks embedded for one query, across all
    # surviving results combined. Chunks beyond this are trimmed down to the
    # ones with the highest keyword overlap against the query (see
    # embedding_service.select_top_chunks).
    EMBEDDING_MAX_TOTAL_CHUNKS: int = 50

    # Shared Gemini chat model for both query contextualization and answer
    # generation.
    GENERATION_MODEL: str = "gemini-3.6-flash"

    # Short-term (thread/session) memory backend for the LangGraph
    # checkpointer (DPR §4.1): "memory" (dev default, resets on restart),
    # "sqlite" (durable, single-process — langgraph-checkpoint-sqlite), or
    # "postgres" (production path, langgraph-checkpoint-postgres — not
    # wired yet, see memory/checkpointer.py).
    CHECKPOINTER_BACKEND: str = "memory"
    CHECKPOINTER_SQLITE_PATH: str = "checkpoints.db"

    # Chat history window passed into query contextualization (DPR §4.4):
    # capped by BOTH the last N turns and a token budget, whichever is
    # tighter.
    CHAT_HISTORY_MAX_TURNS: int = 6
    CHAT_HISTORY_MAX_TOKENS: int = 3000

    # Max concurrent graph executions within one /chat/batch call (DPR §10).
    BATCH_CONCURRENCY_LIMIT: int = 5

    # Real, observed Gemini free-tier limit for embed_content — confirmed
    # firsthand via repeated 429s this project ("limit: 100... FreeTier").
    EMBED_QUOTA_PER_MINUTE: int = 100

    # generateContent free-tier limit — NOT independently confirmed this
    # project (we've never hit a generation 429, only embedding ones). A
    # conservative placeholder pending real observed usage; adjust once
    # actual traffic patterns are known.
    GENERATION_QUOTA_PER_MINUTE: int = 15

    # How long a Tavily search result stays cached in Redis, keyed by the
    # standalone query text (DPR §8).
    SEARCH_CACHE_TTL_SECONDS: int = 3600


@lru_cache
def get_settings() -> Settings:
    return Settings()
