"""Per-day Gemini quota (DPR §6): the real free-tier constraint is 20
generateContent calls/day per project per model — found live on 2026-09-17
when a 429 named quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from app.core.rate_limiter import DailyQuotaExceeded, consume_daily, daily_remaining, mark_daily_exhausted
from app.core.retry import is_daily_quota_error
from app.main import app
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


# --- the route ------------------------------------------------------------------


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
