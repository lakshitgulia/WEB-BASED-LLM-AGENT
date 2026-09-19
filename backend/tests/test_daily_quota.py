"""Per-day Gemini quota (DPR §6): the real free-tier constraint is 20
generateContent calls/day per project per model — found live on 2026-09-17
when a 429 named quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core import rate_limiter
from app.core.rate_limiter import DailyQuotaExceeded, consume_daily, daily_remaining, mark_daily_exhausted
from app.core.retry import gemini_retry, is_daily_quota_error
from app.main import app
from app.services import llm_client
from tests.test_retry import FakeClientError

PACIFIC = ZoneInfo("America/Los_Angeles")


def _epoch(year, month, day, hour, minute=0) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=PACIFIC).timestamp()


# The 429 body is copied from the real failure logged by the 2026-09-17 eval
# run (message text trimmed): a QuotaFailure naming a PER-DAY quota, next to
# a RetryInfo that says "25s" — misleading, since the real wait is hours.
def _quota_error(quota_id: str) -> Exception:
    from langchain_google_genai._common import GoogleGenerativeAIError

    details = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "You exceeded your current quota...",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.Help", "links": []},
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                            "quotaId": quota_id,
                            "quotaDimensions": {"model": "gemini-3.6-flash", "location": "global"},
                            "quotaValue": "20",
                        }
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "25s"},
            ],
        }
    }
    try:
        raise FakeClientError(details)
    except FakeClientError as cause:
        try:
            raise GoogleGenerativeAIError("Error calling model 'gemini-3.6-flash' (RESOURCE_EXHAUSTED)") from cause
        except GoogleGenerativeAIError as wrapped:
            return wrapped


DAILY_429 = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
PER_MINUTE_429 = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"


# --- the limiter -----------------------------------------------------------


def test_consume_daily_allows_exactly_the_limit_then_refuses(fake_redis):
    now = lambda: _epoch(2026, 9, 19, 10)  # noqa: E731
    for _ in range(3):
        consume_daily("generation", 3, redis_client=fake_redis, now_fn=now)
    assert daily_remaining("generation", 3, redis_client=fake_redis, now_fn=now) == 0

    with pytest.raises(DailyQuotaExceeded) as info:
        consume_daily("generation", 3, redis_client=fake_redis, now_fn=now)

    assert info.value.limit == 3
    # refused calls must not push the counter past the limit
    assert daily_remaining("generation", 3, redis_client=fake_redis, now_fn=now) == 0
    assert fake_redis.get("quota:daily:generation:2026-09-19") == "3"


def test_the_budget_resets_at_midnight_pacific_time(fake_redis):
    late = lambda: _epoch(2026, 9, 19, 23, 59)  # noqa: E731
    consume_daily("generation", 1, redis_client=fake_redis, now_fn=late)
    with pytest.raises(DailyQuotaExceeded):
        consume_daily("generation", 1, redis_client=fake_redis, now_fn=late)

    after_midnight = lambda: _epoch(2026, 9, 20, 0, 1)  # noqa: E731
    consume_daily("generation", 1, redis_client=fake_redis, now_fn=after_midnight)  # a new day, a fresh budget


def test_the_exceeded_error_says_when_it_resets_in_user_readable_terms(fake_redis):
    now = lambda: _epoch(2026, 9, 19, 22, 0)  # noqa: E731  (2h until midnight PT)
    consume_daily("generation", 1, redis_client=fake_redis, now_fn=now)
    with pytest.raises(DailyQuotaExceeded) as info:
        consume_daily("generation", 1, redis_client=fake_redis, now_fn=now)

    assert info.value.resets_in_seconds == pytest.approx(2 * 3600)
    message = info.value.user_message
    assert "daily limit" in message and "midnight Pacific Time" in message and "2h" in message


def test_mark_daily_exhausted_trusts_the_provider_over_our_own_counter(fake_redis):
    now = lambda: _epoch(2026, 9, 19, 10)  # noqa: E731
    mark_daily_exhausted("generation", 20, redis_client=fake_redis, now_fn=now)
    with pytest.raises(DailyQuotaExceeded):
        consume_daily("generation", 20, redis_client=fake_redis, now_fn=now)


# --- recognising Google's own daily-quota 429 -------------------------------


def test_a_real_per_day_429_is_recognised_even_through_the_langchain_wrapper():
    assert is_daily_quota_error(_quota_error(DAILY_429)) is True


def test_a_per_minute_429_or_any_other_error_is_not_a_daily_quota_error():
    assert is_daily_quota_error(_quota_error(PER_MINUTE_429)) is False
    assert is_daily_quota_error(ConnectionError("blip")) is False
    assert is_daily_quota_error(ValueError("bug")) is False


# --- the gated LLM ------------------------------------------------------------


class _FakeInner:
    def __init__(self, error=None):
        self.calls = 0
        self._error = error

    def invoke(self, prompt):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return "answer"


@pytest.fixture
def small_budget(mocker):
    mocker.patch("app.services.llm_client.get_settings", return_value=Settings(GENERATION_QUOTA_PER_DAY=2))


def test_gated_llm_counts_every_request_and_stops_before_calling_the_api_when_spent(small_budget):
    inner = _FakeInner()
    llm = llm_client._QuotaGatedLLM(inner)

    assert llm.invoke("a") == "answer"
    assert llm.invoke("b") == "answer"
    with pytest.raises(DailyQuotaExceeded):
        llm.invoke("c")

    assert inner.calls == 2  # the refused call never reached Gemini


def test_gated_llm_turns_a_real_daily_429_into_daily_quota_exceeded_and_never_retries_it(small_budget):
    """Our counter thought there was room, but Google says the day is spent
    (e.g. the same key is used elsewhere). It must be recorded, surfaced
    clearly, and — unlike an ordinary 429 — NOT retried by tenacity.
    """
    inner = _FakeInner(error=_quota_error(DAILY_429))
    llm = llm_client._QuotaGatedLLM(inner)

    @gemini_retry
    def call():
        return llm.invoke("q")

    with pytest.raises(DailyQuotaExceeded) as info:
        call()

    assert isinstance(info.value.__cause__, Exception) and is_daily_quota_error(info.value.__cause__)
    assert inner.calls == 1
    assert daily_remaining("generation", 2) == 0  # provider's word is now our counter


def test_gated_llm_passes_other_errors_through_unchanged(small_budget):
    llm = llm_client._QuotaGatedLLM(_FakeInner(error=ValueError("real bug")))
    with pytest.raises(ValueError):
        llm.invoke("q")


def test_build_structured_llm_returns_the_gated_wrapper(mocker):
    seen = {}

    class _FakeChat:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def with_structured_output(self, schema):
            return _FakeInner()

    mocker.patch("langchain_google_genai.ChatGoogleGenerativeAI", _FakeChat)
    assert isinstance(llm_client.build_structured_llm(object), llm_client._QuotaGatedLLM)
    # The Gemini SDK retries 429/5xx ITSELF (default 6 attempts) — requests our
    # counter never sees. Observed 2026-09-19: Google reported the day spent
    # at a local count of 7. tenacity must be the only retry layer.
    assert seen["max_retries"] == 1


# --- the preflight + the routes ------------------------------------------------


def test_web_search_is_refused_before_spending_tavily_quota_when_the_day_is_spent(mocker, small_budget):
    from app.graph.nodes import web_search_node

    search = mocker.patch("app.services.search_service.search")
    rate_limiter.mark_daily_exhausted("generation", 2)

    with pytest.raises(DailyQuotaExceeded):
        web_search_node({"standalone_query": "anything"})

    search.assert_not_called()


def test_web_search_proceeds_while_budget_remains(mocker, small_budget):
    from app.graph.nodes import web_search_node

    mocker.patch("app.services.search_service.search", return_value=["r"])
    assert web_search_node({"standalone_query": "anything"}) == {"raw_results": ["r"]}


def test_chat_route_answers_429_with_a_clear_message_and_retry_after_when_the_day_is_spent(mocker):
    mocker.patch("app.memory.chat_log.ensure_session", return_value="s")
    delete_if_empty = mocker.patch("app.memory.chat_log.delete_session_if_empty")
    mocker.patch("app.core.concurrency.run", side_effect=DailyQuotaExceeded("generation", 20, 7200))

    response = TestClient(app).post("/chat", json={"message": "hi"})

    assert response.status_code == 429
    assert response.json()["code"] == "daily_quota_exhausted"
    assert "midnight Pacific Time" in response.json()["detail"]
    assert int(response.headers["retry-after"]) >= 7200
    delete_if_empty.assert_called_once_with("s")
