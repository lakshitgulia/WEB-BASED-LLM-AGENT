import json
from functools import lru_cache

import redis

from app.config import get_settings


@lru_cache
def get_redis_client() -> redis.Redis:
    settings = get_settings()
    return redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


def _search_cache_key(query: str) -> str:
    # Shared across sessions/users on purpose (DPR §8) — the same search
    # query returns the same Tavily data regardless of who asked.
    return f"search:{query.strip().lower()}"


def get_cached_search_results(query: str, redis_client=None) -> list[dict] | None:
    client = redis_client or get_redis_client()
    raw = client.get(_search_cache_key(query))
    if raw is None:
        return None
    return json.loads(raw)


def set_cached_search_results(
    query: str,
    results: list[dict],
    redis_client=None,
    ttl_seconds: int | None = None,
) -> None:
    client = redis_client or get_redis_client()
    ttl = ttl_seconds if ttl_seconds is not None else get_settings().SEARCH_CACHE_TTL_SECONDS
    client.setex(_search_cache_key(query), ttl, json.dumps(results))
