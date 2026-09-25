import os

# Tests run mocked pipelines; they must never upload traces even when the
# developer's .env has LANGCHAIN_TRACING_V2=true. Set before anything imports
# app.config (the settings loader exports .env tracing values, never overriding this).
os.environ["LANGCHAIN_TRACING_V2"] = "false"


def _scrub_litellm_dotenv_pollution() -> None:
    """Importing `litellm` (app/llm_gateway) runs dotenv.load_dotenv() as a
    side effect of its own __init__.py, dumping the WHOLE repo-root .env
    file into the real process environment the first time anything imports
    it — discovered 2026-09-22 when a new gateway test broke unrelated
    Settings tests. That's a problem because Settings(_env_file=None, ...)
    is supposed to isolate a test from the real environment, but pydantic-
    settings' env-var source still reads real os.environ even with
    _env_file=None (only the dotenv FILE source is disabled) — so once
    litellm has polluted os.environ, every "isolated" Settings() in every
    test file picks up all 5 real Gemini keys instead of the 1-2 a test
    explicitly constructed. Force the import now, once, and strip whatever
    it added immediately, before any test runs.
    """
    before = set(os.environ)
    import litellm

    assert litellm.completion  # touch the module so it isn't flagged as an unused import
    for name in set(os.environ) - before:
        del os.environ[name]


_scrub_litellm_dotenv_pollution()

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

    def incr(self, name, amount=1):
        self._strings[name] = str(int(self._strings.get(name, 0)) + amount)
        return int(self._strings[name])

    def decr(self, name, amount=1):
        self._strings[name] = str(int(self._strings.get(name, 0)) - amount)
        return int(self._strings[name])


@pytest.fixture
def fake_redis():
    return FakeRedis()


@pytest.fixture(autouse=True)
def _no_real_local_embedding_model(mocker):
    """No test may load the real bge-small model (slow, and it may not be on
    disk): reading it raises unless a test patches the reader itself, and the
    once-per-process model cache starts empty for every test.
    """
    mocker.patch(
        "app.services.embedding_service._read_local_model_from_disk",
        side_effect=RuntimeError("tests must not load the real local embedding model"),
    )
    mocker.patch("app.services.embedding_service._local_model", None)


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
