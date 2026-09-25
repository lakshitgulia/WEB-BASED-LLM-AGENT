"""The Gemini key pool (app/services/gemini_key_pool.py): the only place that
decides which key a call uses, falls back on a daily-quota 429, and keeps the
combined budget.
"""

import logging

import pytest

from app.config import Settings
from app.core.rate_limiter import DailyQuotaExceeded, daily_remaining, mark_daily_exhausted
from app.core.retry import gemini_retry
from app.services import embedding_service, llm_client
from app.services.gemini_key_pool import GeminiKeyPool, Served, get_embedding_key_pool, get_key_pool
from tests.test_daily_quota import DAILY_429, PER_MINUTE_429, _quota_error

LIMIT = 2
EMBED_LIMIT = 5
EMBED_DAILY_429 = "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"  # the real quotaId, 2026-09-24


class _Api:
    """Stands in for Gemini: each key either answers or raises, and every
    call is recorded, so a test can prove which keys were actually touched.
    """

    def __init__(self, behaviour: dict):
        self.behaviour = behaviour
        self.calls: list[str] = []

    def __call__(self, api_key: str):
        self.calls.append(api_key)
        outcome = self.behaviour[api_key]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def pool():
    return GeminiKeyPool(["primary-key", "secondary-key"], per_key_daily_limit=LIMIT)


# --- fallback ---------------------------------------------------------------------


def test_a_daily_429_on_the_primary_falls_back_to_the_secondary_which_serves_the_call(pool):
    api = _Api({"primary-key": _quota_error(DAILY_429), "secondary-key": "answer"})

    served = pool.call(api)

    assert served == Served("answer", "key-2")  # which key served, without revealing it
    assert api.calls == ["primary-key", "secondary-key"]  # one attempt each — "retries once"


def test_once_the_primary_is_known_spent_later_calls_skip_it_without_touching_the_api(pool):
    api = _Api({"primary-key": _quota_error(DAILY_429), "secondary-key": "answer"})
    pool.call(api)
    api.calls.clear()

    assert pool.call(api).key_label == "key-2"
    assert api.calls == ["secondary-key"]  # the spent key was not tried again


def test_a_primary_spent_by_our_own_counter_is_skipped_before_any_api_call(pool):
    mark_daily_exhausted("generation:key-1", LIMIT)
    api = _Api({"primary-key": "never", "secondary-key": "answer"})

    assert pool.call(api).key_label == "key-2"
    assert api.calls == ["secondary-key"]


def test_the_primary_serves_while_it_has_budget_and_the_secondary_is_untouched(pool):
    api = _Api({"primary-key": "answer", "secondary-key": "never"})

    assert pool.call(api) == Served("answer", "key-1")
    assert api.calls == ["primary-key"]


# --- every key spent: a clean failure, not a loop -------------------------------------


def test_when_both_keys_report_a_daily_429_the_call_fails_cleanly_after_one_attempt_each(pool):
    api = _Api({"primary-key": _quota_error(DAILY_429), "secondary-key": _quota_error(DAILY_429)})

    with pytest.raises(DailyQuotaExceeded) as info:
        pool.call(api)

    assert api.calls == ["primary-key", "secondary-key"]  # bounded: no retry storm, no third attempt
    assert info.value.limit == 2 * LIMIT  # the message states the COMBINED budget
    assert "midnight Pacific Time" in info.value.user_message
    assert pool.remaining() == 0


def test_a_pool_already_known_spent_refuses_without_touching_the_api_at_all(pool):
    mark_daily_exhausted("generation:key-1", LIMIT)
    mark_daily_exhausted("generation:key-2", LIMIT)
    api = _Api({"primary-key": "never", "secondary-key": "never"})

    with pytest.raises(DailyQuotaExceeded):
        pool.call(api)

    assert api.calls == []


def test_tenacity_does_not_retry_an_exhausted_pool(pool):
    """The 'no silent retry storm' guarantee end to end: the app's real retry
    layer wraps pool.call, and DailyQuotaExceeded must not be retried by it.
    """
    api = _Api({"primary-key": _quota_error(DAILY_429), "secondary-key": _quota_error(DAILY_429)})

    @gemini_retry
    def guarded():
        return pool.call(api)

    with pytest.raises(DailyQuotaExceeded):
        guarded()

    assert len(api.calls) == 2  # one pass over the keys, total


# --- three keys (any N) ---------------------------------------------------------------------------


@pytest.fixture
def pool3():
    return GeminiKeyPool(["k1", "k2", "k3"], per_key_daily_limit=LIMIT)


def test_three_keys_key1_exhausted_then_key2_exhausted_then_key3_serves(pool3):
    api = _Api({"k1": _quota_error(DAILY_429), "k2": _quota_error(DAILY_429), "k3": "answer"})

    served = pool3.call(api)

    assert served == Served("answer", "key-3")
    assert api.calls == ["k1", "k2", "k3"]  # in order, each tried exactly once
    assert (pool3.capacity, pool3.remaining()) == (3 * LIMIT, LIMIT - 1)  # 60 in production terms: 3 keys x per-key limit


def test_three_keys_all_exhausted_fails_cleanly_after_one_attempt_each(pool3):
    api = _Api({k: _quota_error(DAILY_429) for k in ("k1", "k2", "k3")})

    with pytest.raises(DailyQuotaExceeded) as info:
        pool3.call(api)

    assert api.calls == ["k1", "k2", "k3"]
    assert info.value.limit == 3 * LIMIT
    assert pool3.remaining() == 0


def test_three_keys_later_calls_skip_every_known_spent_key(pool3):
    api = _Api({"k1": _quota_error(DAILY_429), "k2": _quota_error(DAILY_429), "k3": "answer"})
    pool3.call(api)
    api.calls.clear()

    assert pool3.call(api).key_label == "key-3"
    assert api.calls == ["k3"]


# --- only a daily-quota 429 moves to the next key ------------------------------------------


@pytest.mark.parametrize(
    "error",
    [_quota_error(PER_MINUTE_429), ValueError("real bug"), ConnectionError("outage")],
    ids=["per-minute 429", "bug", "outage"],
)
def test_any_other_error_propagates_untouched_and_does_not_switch_keys(pool, error):
    """A real outage must not be masked by hopping keys."""
    api = _Api({"primary-key": error, "secondary-key": "never"})

    with pytest.raises(type(error)):
        pool.call(api)

    assert api.calls == ["primary-key"]


# --- a provider 5xx --------------------------------------------------------------------------


def _overloaded():
    from langchain_google_genai.chat_models import GoogleAPIError

    return GoogleAPIError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "This model is currently experiencing high demand."}})


def test_a_503_is_reraised_untouched_does_not_switch_keys_and_IS_charged(pool):
    """Charged on purpose: on 2026-09-20 Google's own 429 arrived at a local
    count of 12 — 11 served calls plus 9 answered with 503 add up to exactly
    the key's 20/day. Refunding 503s (tried, then reverted) under-counts and
    sends calls into a real 429.
    """
    api = _Api({"primary-key": _overloaded(), "secondary-key": "never"})

    with pytest.raises(type(_overloaded())):
        pool.call(api)

    assert api.calls == ["primary-key"]  # an outage is not masked by hopping keys
    assert daily_remaining("generation:key-1", LIMIT) == LIMIT - 1


def test_an_overloaded_call_now_costs_two_quota_units_not_three(mocker):
    """The live failure of 2026-09-20: a single overloaded turn burned 3 of a
    key's 20 daily calls (Google charges 503'd requests). Through the pool and
    the app's real retry layer it is now 2 — the first attempt plus one retry.
    """
    big_pool = GeminiKeyPool(["primary-key", "secondary-key"], per_key_daily_limit=10)
    api = _Api({"primary-key": _overloaded(), "secondary-key": "never"})

    @gemini_retry
    def guarded():
        return big_pool.call(api)

    mocker.patch.object(guarded.retry, "sleep")
    with pytest.raises(type(_overloaded())):
        guarded()

    assert len(api.calls) == 2
    assert big_pool.remaining() == 2 * 10 - 2  # two units spent, not three


# --- accounting -------------------------------------------------------------------------


def test_the_budget_is_summed_across_keys_and_each_call_is_charged_to_the_key_that_served_it(pool):
    assert (pool.capacity, pool.remaining()) == (2 * LIMIT, 2 * LIMIT)

    api = _Api({"primary-key": "ok", "secondary-key": "ok"})
    for _ in range(3):  # 2 spend the primary's budget, the 3rd falls to the secondary
        pool.call(api)

    assert daily_remaining("generation:key-1", LIMIT) == 0
    assert daily_remaining("generation:key-2", LIMIT) == 1
    assert pool.remaining() == 1
    assert api.calls == ["primary-key", "primary-key", "secondary-key"]


def test_the_provider_overrides_our_count_and_the_combined_total_follows(pool):
    api = _Api({"primary-key": _quota_error(DAILY_429), "secondary-key": "ok"})

    pool.call(api)  # our counter thought the primary had room; Google said no

    assert pool.remaining() == LIMIT - 1  # primary: 0 (per Google), secondary: 1 left after serving


def test_ensure_capacity_refuses_only_when_no_key_has_budget_left(pool):
    pool.ensure_capacity()
    mark_daily_exhausted("generation:key-1", LIMIT)
    pool.ensure_capacity()  # the secondary still has budget
    mark_daily_exhausted("generation:key-2", LIMIT)
    with pytest.raises(DailyQuotaExceeded):
        pool.ensure_capacity()


# --- construction and secrecy -----------------------------------------------------------------


def test_blank_and_duplicate_keys_are_dropped_and_order_is_kept():
    pool = GeminiKeyPool(["", "a", "a", "b"], per_key_daily_limit=LIMIT)
    assert pool.capacity == 2 * LIMIT
    assert pool.call(lambda key: key) == Served("a", "key-1")


def test_a_pool_with_no_key_fails_with_a_clear_message():
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        GeminiKeyPool(["", None], per_key_daily_limit=LIMIT)


def test_no_key_material_reaches_the_repr_the_logs_or_the_error_message(pool, caplog):
    api = _Api({"primary-key": _quota_error(DAILY_429), "secondary-key": _quota_error(DAILY_429)})

    with caplog.at_level(logging.DEBUG), pytest.raises(DailyQuotaExceeded) as info:
        pool.call(api)

    everything = repr(pool) + info.value.user_message + caplog.text
    assert "primary-key" not in everything and "secondary-key" not in everything
    assert "key-1" in caplog.text  # ...but the fallback IS visible, by label


def test_settings_pick_up_any_number_of_numbered_keys_in_numeric_order():
    """Regression: the accessor once hardcoded GEMINI_API_KEY_2, so a third key
    in .env was silently ignored and the pool stayed at 2 keys / 40 calls.
    """
    settings = Settings(_env_file=None, GOOGLE_API_KEY="p", GEMINI_API_KEY_10="k10", GEMINI_API_KEY_3="k3", GEMINI_API_KEY_2="k2", GEMINI_API_KEY_4="k4")
    assert settings.gemini_api_keys == ["p", "k2", "k3", "k4", "k10"]  # numeric, not lexicographic (10 after 4)
    assert GeminiKeyPool(settings.gemini_api_keys, per_key_daily_limit=20).capacity == 100


def test_numbered_keys_are_read_from_the_real_environment_not_just_dotenv(monkeypatch):
    """Docker's `env_file:` delivers .env as real environment variables."""
    monkeypatch.setenv("GEMINI_API_KEY_2", "e2")
    monkeypatch.setenv("GEMINI_API_KEY_3", "e3")
    assert Settings(_env_file=None, GOOGLE_API_KEY="p").gemini_api_keys == ["p", "e2", "e3"]


def test_numbered_keys_are_read_from_a_dotenv_file_and_the_environment_wins(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text("GOOGLE_API_KEY=p\nGEMINI_API_KEY_2=file2\nGEMINI_API_KEY_3=file3\nGROQ_API_KEY=unrelated\n")
    assert Settings(_env_file=str(dotenv)).gemini_api_keys == ["p", "file2", "file3"]

    monkeypatch.setenv("GEMINI_API_KEY_2", "env2")
    assert Settings(_env_file=str(dotenv)).gemini_api_keys == ["p", "env2", "file3"]


def test_blank_numbered_keys_and_unrelated_settings_are_ignored():
    settings = Settings(_env_file=None, GOOGLE_API_KEY="p", GEMINI_API_KEY_2="", GEMINI_API_KEY_3="k3", GEMINI_API_KEY_X="nope", GROQ_API_KEY="unrelated")
    assert settings.gemini_api_keys == ["p", "k3"]


def test_settings_expose_the_keys_primary_first_and_skip_blanks():
    both = Settings(_env_file=None, GOOGLE_API_KEY="p", GEMINI_API_KEY_2="s")
    only_second = Settings(_env_file=None, GOOGLE_API_KEY="", GEMINI_API_KEY_2="s")
    assert both.gemini_api_keys == ["p", "s"]
    assert only_second.gemini_api_keys == ["s"]


# --- wired into the real call sites --------------------------------------------------------------


@pytest.fixture
def two_keys(mocker):
    settings = Settings(
        _env_file=None, GOOGLE_API_KEY="primary-key", GEMINI_API_KEY_2="secondary-key",
        GENERATION_QUOTA_PER_DAY=LIMIT, EMBED_QUOTA_PER_DAY=EMBED_LIMIT,
    )
    mocker.patch("app.services.gemini_key_pool.get_settings", return_value=settings)
    mocker.patch("app.services.llm_client.get_settings", return_value=settings)


def _fake_chat(mocker, behaviour: dict):
    """Patch ChatGoogleGenerativeAI so a client built for a key behaves as
    `behaviour[key]` says; returns the list of (api_key, kwargs) it was built with.
    """
    built = []

    class _Client:
        def __init__(self, api_key):
            self._api_key = api_key

        def invoke(self, prompt):
            outcome = behaviour[self._api_key]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class _Chat:
        def __init__(self, **kwargs):
            built.append(kwargs)
            self._api_key = kwargs["google_api_key"]

        def with_structured_output(self, schema):
            return _Client(self._api_key)

    mocker.patch("langchain_google_genai.ChatGoogleGenerativeAI", _Chat)
    return built


def test_build_structured_llm_falls_back_to_the_secondary_key_through_the_real_retry_wrapper(mocker, two_keys):
    built = _fake_chat(mocker, {"primary-key": _quota_error(DAILY_429), "secondary-key": "answer"})
    llm = llm_client.build_structured_llm(object)

    assert llm_client.invoke_structured(llm, "q") == "answer"

    assert [b["google_api_key"] for b in built] == ["primary-key", "secondary-key"]
    # The SDK's own hidden retries (default 6, uncounted) stay off: tenacity + the pool are the only retry layers.
    assert all(b["max_retries"] == 1 for b in built)


def test_build_structured_llm_fails_with_daily_quota_exceeded_when_both_keys_are_spent(mocker, two_keys):
    built = _fake_chat(mocker, {"primary-key": _quota_error(DAILY_429), "secondary-key": _quota_error(DAILY_429)})
    llm = llm_client.build_structured_llm(object)

    with pytest.raises(DailyQuotaExceeded):
        llm_client.invoke_structured(llm, "q")

    assert len(built) == 2  # each key's client built once, each tried once — nothing more


def test_the_generation_preflight_reads_the_pool(mocker, two_keys):
    llm_client.ensure_generation_capacity()
    mark_daily_exhausted("generation:key-1", LIMIT)
    llm_client.ensure_generation_capacity()  # the spare key still has budget
    mark_daily_exhausted("generation:key-2", LIMIT)
    with pytest.raises(DailyQuotaExceeded):
        llm_client.ensure_generation_capacity()


def test_web_search_is_refused_before_spending_tavily_quota_only_when_every_key_is_spent(mocker, two_keys):
    """gemini_only=True only: real traffic (default) must NOT refuse early
    just because Gemini is exhausted — the Phase 8 gateway can still serve
    it via Groq/OpenRouter/HF, so an early refusal there would be wrong.
    """
    from app.graph.nodes import web_search_node

    search = mocker.patch("app.services.search_service.search", return_value=["r"])

    mark_daily_exhausted("generation:key-1", LIMIT)
    assert web_search_node({"standalone_query": "q", "gemini_only": True}) == {"raw_results": ["r"]}  # the spare key covers it

    mark_daily_exhausted("generation:key-2", LIMIT)
    search.reset_mock()
    with pytest.raises(DailyQuotaExceeded):
        web_search_node({"standalone_query": "q", "gemini_only": True})
    search.assert_not_called()


def test_web_search_does_not_refuse_early_for_real_gateway_enabled_traffic(mocker, two_keys):
    """The counterpart to the test above: with gemini_only unset (real
    traffic's default), web_search_node must proceed even with every
    Gemini key exhausted -- the gateway may still serve the turn.
    """
    from app.graph.nodes import web_search_node

    search = mocker.patch("app.services.search_service.search", return_value=["r"])
    mark_daily_exhausted("generation:key-1", LIMIT)
    mark_daily_exhausted("generation:key-2", LIMIT)

    assert web_search_node({"standalone_query": "q"}) == {"raw_results": ["r"]}
    search.assert_called_once()


# --- embeddings: their own per-key, per-text daily budget -------------------------------
# Found live 2026-09-24: embeddings always used the generation pool's active
# key, uncounted, so one project's 1,000-texts/day embed cap ran dry with no
# move to another key -- and the retry layer treated the spent 429 as
# retryable (its RetryInfo said 59s) instead of failing.


def _fake_embeddings(mocker, behaviour: dict):
    """Patch GoogleGenerativeAIEmbeddings so a client built for a key embeds
    as `behaviour[key]` says (an exception to raise, or anything else to
    succeed). Returns the (api_key, text_count) of every embed call made.
    """
    calls = []

    class _Client:
        def __init__(self, *, google_api_key, **_kwargs):
            self._key = google_api_key

        def _embed(self, count):
            calls.append((self._key, count))
            outcome = behaviour[self._key]
            if isinstance(outcome, Exception):
                raise outcome
            return [[0.1, 0.2, 0.3]] * count

        def embed_documents(self, texts):
            return self._embed(len(texts))

        def embed_query(self, _text):
            return self._embed(1)[0]

    mocker.patch("app.services.embedding_service.GoogleGenerativeAIEmbeddings", _Client)
    return calls


def test_a_daily_embed_429_on_the_primary_moves_the_same_call_to_the_next_key(mocker, two_keys):
    calls = _fake_embeddings(mocker, {"primary-key": _quota_error(EMBED_DAILY_429), "secondary-key": "ok"})

    vectors = embedding_service._build_embeddings(3).embed_documents(["a", "b", "c"])

    assert len(vectors) == 3
    assert calls == [("primary-key", 3), ("secondary-key", 3)]
    assert daily_remaining("embedding:key-1", EMBED_LIMIT) == 0  # Google's word trusted over our counter
    assert daily_remaining("embedding:key-2", EMBED_LIMIT) == EMBED_LIMIT - 3


def test_a_known_spent_embedding_key_is_skipped_without_touching_the_api(mocker, two_keys):
    calls = _fake_embeddings(mocker, {"primary-key": "ok", "secondary-key": "ok"})
    mark_daily_exhausted("embedding:key-1", EMBED_LIMIT)

    embedding_service._build_embeddings(1).embed_query("q")

    assert calls == [("secondary-key", 1)]


def test_embeddings_are_charged_per_text_and_a_key_without_room_for_the_whole_batch_is_skipped(mocker, two_keys):
    calls = _fake_embeddings(mocker, {"primary-key": "ok", "secondary-key": "ok"})
    embeddings = embedding_service._build_embeddings(3)

    embeddings.embed_documents(["a", "b", "c"])  # key-1: 3 of 5 used
    embeddings.embed_documents(["d", "e", "f"])  # 2 left on key-1 is not room for 3

    assert calls == [("primary-key", 3), ("secondary-key", 3)]
    assert daily_remaining("embedding:key-1", EMBED_LIMIT) == 2  # the refused batch left no partial charge


def test_embedding_and_generation_budgets_are_independent(mocker, two_keys):
    calls = _fake_embeddings(mocker, {"primary-key": "ok", "secondary-key": "ok"})
    mark_daily_exhausted("generation:key-1", LIMIT)

    embedding_service._build_embeddings(1).embed_query("q")
    assert calls == [("primary-key", 1)]  # a spent GENERATION budget doesn't move embeddings

    mark_daily_exhausted("embedding:key-2", EMBED_LIMIT)
    assert get_key_pool().remaining() == LIMIT  # ...and a spent EMBEDDING budget doesn't touch generation


def test_when_every_key_is_spent_embedding_fails_fast_with_a_plain_error_and_details_in_the_log(mocker, two_keys, caplog):
    calls = _fake_embeddings(mocker, {"primary-key": _quota_error(EMBED_DAILY_429), "secondary-key": _quota_error(EMBED_DAILY_429)})

    with caplog.at_level(logging.WARNING, logger="app.services.gemini_key_pool"):
        with pytest.raises(DailyQuotaExceeded) as excinfo:
            embedding_service._build_embeddings(2).embed_documents(["a", "b"])

    assert calls == [("primary-key", 2), ("secondary-key", 2)]  # one attempt per key, nothing more
    message = excinfo.value.user_message
    assert message.startswith("The search service has reached its daily limit. Please try again after it resets in about ")
    assert "embed" not in message.lower() and str(2 * EMBED_LIMIT) not in message and "key" not in message

    log = caplog.text  # the detail lives server-side only
    assert "key-1" in log and "key-2" in log and EMBED_DAILY_429 in log
    assert f"2 keys x {EMBED_LIMIT} = {2 * EMBED_LIMIT} per day" in log


def test_a_turn_whose_gemini_embeddings_are_spent_everywhere_moves_to_local_without_any_retry_wait(mocker, two_keys):
    """End to end through embed_and_retrieve: the retry layer around
    add_documents must not sleep on a spent day (the old behaviour treated the
    429's claimed ~59s as retryable) -- the turn goes straight to the local model."""
    import chromadb
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from app.services.search_service import SearchResult

    calls = _fake_embeddings(mocker, {"primary-key": _quota_error(EMBED_DAILY_429), "secondary-key": _quota_error(EMBED_DAILY_429)})
    sleep = mocker.patch.object(embedding_service._add_documents_with_retry.retry, "sleep")
    mocker.patch.object(embedding_service, "_build_local_embeddings", return_value=DeterministicFakeEmbedding(size=384))
    results = [SearchResult(title="A", url="https://a.example", content="Solar panels in the cold. " * 20)]

    result = embedding_service.embed_and_retrieve("solar?", results, client=chromadb.EphemeralClient())

    assert result.retrieved_chunks
    sleep.assert_not_called()
    assert [key for key, _ in calls] == ["primary-key", "secondary-key"]  # each Gemini key once, then local


def test_get_embedding_key_pool_is_built_from_settings(two_keys):
    assert get_embedding_key_pool().capacity == 2 * EMBED_LIMIT


def test_get_key_pool_is_built_from_settings(two_keys):
    pool = get_key_pool()
    assert pool.capacity == 2 * LIMIT
