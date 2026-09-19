import os

# Tests run mocked pipelines; they must never upload traces even when the
# developer's .env has LANGCHAIN_TRACING_V2=true. Set before anything imports
# app.config (the settings loader exports .env tracing values, never overriding this).
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import pytest


class FakePipeline:
    def __init__(self, client: "FakeRedis"):
        self._client = client
        self._ops: list[tuple] = []

    def zremrangebyscore(self, name, min_score, max_score):
        self._ops.append(("zremrangebyscore", name, min_score, max_score))
        return self

    def zcard(self, name):
        self._ops.append(("zcard", name))
        return self

    def execute(self):
        results = [getattr(self._client, op[0])(*op[1:]) for op in self._ops]
        self._ops = []
        return results


class FakeRedis:
    """Minimal in-memory stand-in for redis-py's sync client, implementing
    only the operations this project's cache/rate-limiter code actually
    uses. Lets the mocked test tier exercise the real caching and
    rate-limiting LOGIC without needing a real Redis server — no live
    service required for the default suite, matching every other external
    dependency in this project's test design (DeterministicFakeEmbedding,
    chromadb.EphemeralClient, etc.).
    """

    def __init__(self):
        self._zsets: dict[str, dict[str, float]] = {}
        self._strings: dict[str, str] = {}

    # --- sorted sets (rate limiter) ---
    def zadd(self, name, mapping):
        self._zsets.setdefault(name, {}).update(mapping)
        return len(mapping)

    def zremrangebyscore(self, name, min_score, max_score):
        z = self._zsets.get(name, {})
        to_remove = [member for member, score in z.items() if min_score <= score <= max_score]
        for member in to_remove:
            del z[member]
        return len(to_remove)

    def zcard(self, name):
        return len(self._zsets.get(name, {}))

    def zrange(self, name, start, end, withscores=False, **kwargs):
        items = sorted(self._zsets.get(name, {}).items(), key=lambda kv: kv[1])
        sliced = items[start:] if end == -1 else items[start : end + 1]
        return sliced if withscores else [member for member, _score in sliced]

    def expire(self, name, time_seconds):
        return True  # no real TTL sweep in the fake; nothing here depends on it

    def pipeline(self, transaction=True):
        return FakePipeline(self)

    # --- strings (search-result cache) ---
    def get(self, name):
        return self._strings.get(name)

    def setex(self, name, time_seconds, value):
        self._strings[name] = value
        return True

    def set(self, name, value, **kwargs):
        self._strings[name] = str(value)
        return True

    def incr(self, name):
        self._strings[name] = str(int(self._strings.get(name, 0)) + 1)
        return int(self._strings[name])

    def decr(self, name):
        self._strings[name] = str(int(self._strings.get(name, 0)) - 1)
        return int(self._strings[name])


@pytest.fixture
def fake_redis():
    return FakeRedis()


@pytest.fixture(autouse=True)
def _hermetic_redis(mocker):
    """No test may touch a real Redis (one may well be running on a dev
    machine): the limiter's and the cache's default client accessors both
    hand out a throwaway FakeRedis. Tests that pass their own `fake_redis`
    explicitly are unaffected.
    """
    shared = FakeRedis()
    mocker.patch("app.core.rate_limiter.get_redis_client", return_value=shared)
    mocker.patch("app.core.cache.get_redis_client", return_value=shared)
