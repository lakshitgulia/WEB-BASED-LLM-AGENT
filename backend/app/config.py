import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

# The real .env lives at the repo root (README.md: `cp ../.env.example
# ../.env`), one level above backend/. A bare "env_file=.env" resolves
# relative to the process's CWD, not this file's location — so it silently
# found nothing (and every live key came back None) whenever the backend
# was started the documented way (`cd backend && uvicorn app.main:app`),
# since CWD is backend/, not the repo root, and there's no backend/.env.
# This was never caught earlier because nothing exercised live keys before
# this round. Resolving relative to this file, not CWD, fixes it for every
# entrypoint (uvicorn, pytest, the eval harness, Docker) without requiring
# a specific working directory. A literal ".env" is kept as a fallback so
# a CWD-local .env (e.g. a differently laid-out Docker image) still wins
# if one happens to exist there.
_REPO_ROOT_ENV = Path(__file__).resolve().parent.parent.parent / ".env"
# Order matters: pydantic-settings applies later files as overrides on top
# of earlier ones, so the repo-root file is the base and a CWD-local .env
# (if one exists too, e.g. a Docker image with its own) wins on conflicts.
_ENV_FILE = (str(_REPO_ROOT_ENV), ".env")


_NUMBERED_GEMINI_KEY = re.compile(r"gemini_api_key_(\d+)")


class _NumberedGeminiKeys(PydanticBaseSettingsSource):
    """Collects every GEMINI_API_KEY_<N> — from .env, the real environment
    (how Docker's `env_file:` delivers them) and init kwargs — into
    Settings.GEMINI_KEYS_BY_NUMBER, so the pool size is whatever is configured
    rather than a fixed list of declared fields. The real environment beats
    .env, as with every other setting.
    """

    def __init__(self, settings_cls, init_settings, env_settings, dotenv_settings):
        super().__init__(settings_cls)
        self._sources = (dotenv_settings, env_settings)
        self._init_settings = init_settings

    def get_field_value(self, field, field_name):  # required by the base class; __call__ does the work
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        merged: dict[str, str] = {}
        for source in self._sources:
            merged.update(source.env_vars)
        merged.update({name.lower(): value for name, value in self._init_settings.init_kwargs.items()})
        found = {int(m.group(1)): value for name, value in merged.items() if (m := _NUMBERED_GEMINI_KEY.fullmatch(name)) and value}
        return {"GEMINI_KEYS_BY_NUMBER": found}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings):
        return (
            init_settings,
            env_settings,
            _NumberedGeminiKeys(settings_cls, init_settings, env_settings, dotenv_settings),
            dotenv_settings,
            file_secret_settings,
        )

    # External API keys — optional at startup; required only when the
    # corresponding service is actually called.
    GOOGLE_API_KEY: Optional[str] = None
    # Any number of extra Gemini keys as GEMINI_API_KEY_2, GEMINI_API_KEY_3, ...
    # (each ideally from a separate Google account/project — each project has
    # its own daily cap). Collected by _NumberedGeminiKeys above; read ONLY by
    # app/services/gemini_key_pool.py, via `gemini_api_keys` below.
    GEMINI_KEYS_BY_NUMBER: dict[int, str] = {}
    TAVILY_API_KEY: Optional[str] = None
    LANGCHAIN_API_KEY: Optional[str] = None
    # Phase 8 LLM gateway providers (app/llm_gateway/router_config.py). Each is
    # optional: a provider missing its key is simply left out of the model_list.
    GROQ_API_KEY: Optional[str] = None
    OPENROUTER_API_KEY: Optional[str] = None
    HUGGINGFACE_API_KEY: Optional[str] = None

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
    # "postgres" (documented stub only — raises NotImplementedError; see
    # memory/checkpointer.py).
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
    # Per key (Google Cloud project), counted per embedded TEXT — Google's own
    # 429 body on 2026-09-24 named quotaId
    # "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier" with
    # quotaValue 1000. Tracked by gemini_key_pool.get_embedding_key_pool.
    EMBED_QUOTA_PER_DAY: int = 1000

    # generateContent budget PER DAY, per Google Cloud project, per model —
    # i.e. PER KEY: app/services/gemini_key_pool.py counts each key against
    # this and reports the sum (this x number of keys) as the total budget.
    # Real, observed limit for gemini-3.6-flash on the free tier: Google's
    # own 429 body on 2026-09-17 named quotaId
    # "GenerateRequestsPerDayPerProjectPerModel-FreeTier" with quotaValue 20
    # (Google no longer publishes free-tier numbers, so this is the only
    # trustworthy source). It replaces the earlier per-MINUTE placeholder,
    # which paced the wrong dimension. Enforced by app/core/rate_limiter.py
    # (consume_daily), counted per request incl. retries, reset at midnight
    # Pacific Time. Keys from the SAME Google project share one budget; only
    # keys from separate projects add capacity (DPR §6). Raise it if the
    # project moves to a paid tier.
    GENERATION_QUOTA_PER_DAY: int = 20

    # How long a Tavily search result stays cached in Redis, keyed by the
    # standalone query text (DPR §8).
    SEARCH_CACHE_TTL_SECONDS: int = 3600

    # Base URL of the standalone host-side ColPali process (Phase 9
    # Workstream B, DPR §20.4/v12) — a developer-machine-only sidecar, never
    # started by docker-compose, never present in a deployed environment.
    # `app/services/colpali_service.py` is the only reader. Defaults to
    # `host.docker.internal`, matching how a Dockerized backend reaches a
    # process on its host machine; override to http://localhost:8077 in
    # .env when running the backend itself directly on the Mac (outside
    # Docker) instead. Port 8077 is colpali_host/main.py's fixed port — see
    # colpali_host/README.md for why that port was chosen.
    COLPALI_SERVICE_URL: str = "http://host.docker.internal:8077"

    # Phase 9 Workstream A (DPR §20.2 pseudocode): below this average
    # characters-per-page, Docling's plain text extraction is treated as
    # too poor to answer from and app/graph/nodes.py::docling_extract_node
    # falls back to the ColPali vision path instead. DPR does not pin an
    # exact number, so this picks a conservative floor: a genuinely
    # text-based page (even a sparse one — a title page, a short memo)
    # comfortably clears a few hundred characters, while a scanned/
    # image-only page with no real text layer extracts to roughly zero.
    # 100 sits well below normal prose density (a typical prose page is
    # 1500-3000+ chars) so it only triggers on pages that are genuinely
    # near-blank of extractable text, not merely short.
    MIN_CHARS_PER_PAGE_THRESHOLD: int = 100

    @property
    def gemini_api_keys(self) -> list[str]:
        """The configured Gemini keys: GOOGLE_API_KEY first, then GEMINI_API_KEY_<N>
        in ascending N, blanks dropped. The only way code outside the key pool
        should ever ask for them — and it shouldn't: go through get_key_pool().
        """
        numbered = [key for _, key in sorted(self.GEMINI_KEYS_BY_NUMBER.items())]
        return [key for key in [self.GOOGLE_API_KEY, *numbered] if key]


def _export_tracing_env(settings: Settings) -> None:
    """LangChain/LangSmith read their tracing config from os.environ only, and
    pydantic-settings does not put .env values there. Without this,
    LANGCHAIN_TRACING_V2=true in .env silently traced nothing — the reason the
    LangSmith project stayed empty (verified 2026-09-19). A variable already
    set in the real environment wins, so it can still be overridden per run.
    """
    if not settings.LANGCHAIN_TRACING_V2:
        return  # disabled is LangChain's default; nothing to export (or leak)
    exported = {
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_PROJECT": settings.LANGCHAIN_PROJECT,
        "LANGCHAIN_API_KEY": settings.LANGCHAIN_API_KEY,
    }
    for name, value in exported.items():
        if value:
            os.environ.setdefault(name, value)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    _export_tracing_env(settings)
    return settings
