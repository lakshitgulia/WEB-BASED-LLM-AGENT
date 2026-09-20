import pytest

from app.core.retry import extract_retry_delay_seconds, gemini_retry


class FakeClientError(Exception):
    """Stands in for google.genai.errors.ClientError's shape — carries the
    same `.details` structured body real Gemini 429s return, which is what
    extract_retry_delay_seconds actually reads.
    """

    def __init__(self, details):
        self.details = details
        super().__init__(str(details))


def _make_429_error(retry_delay_seconds: float) -> Exception:
    from langchain_google_genai._common import GoogleGenerativeAIError

    details = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "You exceeded your current quota, please check your plan and billing details.",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.Help", "links": []},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": f"{retry_delay_seconds}s"},
            ],
        }
    }
    cause = FakeClientError(details)
    # langchain_google_genai wraps the real error as `... from e` — replicate
    # that exact chain so extract_retry_delay_seconds has to walk __cause__.
    try:
        raise cause
    except FakeClientError as e:
        try:
            raise GoogleGenerativeAIError("Error embedding content (RESOURCE_EXHAUSTED): 429 ...") from e
        except GoogleGenerativeAIError as wrapped:
            return wrapped


def test_extract_retry_delay_seconds_parses_the_structured_retry_info_field():
    error = _make_429_error(24.317433676)
    assert extract_retry_delay_seconds(error) == 24.317433676


def test_extract_retry_delay_seconds_returns_none_when_there_is_no_retry_info():
    assert extract_retry_delay_seconds(ConnectionError("boom")) is None
    assert extract_retry_delay_seconds(TimeoutError()) is None


def test_gemini_retry_waits_exactly_the_servers_retry_delay_on_a_429(mocker):
    error = _make_429_error(24.317433676)
    call_count = {"n": 0}

    @gemini_retry
    def flaky():
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise error
        return "ok"

    recorded_sleeps = []
    mocker.patch.object(flaky.retry, "sleep", side_effect=recorded_sleeps.append)

    result = flaky()

    assert result == "ok"
    assert recorded_sleeps == [24.317433676], "should wait exactly the server's retryDelay, not a generic backoff"


def test_gemini_retry_falls_back_to_exponential_backoff_without_a_retry_delay(mocker):
    call_count = {"n": 0}

    @gemini_retry
    def flaky():
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise ConnectionError("network blip")
        return "ok"

    recorded_sleeps = []
    mocker.patch.object(flaky.retry, "sleep", side_effect=recorded_sleeps.append)

    result = flaky()

    assert result == "ok"
    assert len(recorded_sleeps) == 1
    assert 1 <= recorded_sleeps[0] <= 10  # wait_exponential(multiplier=1, min=1, max=10)


def test_gemini_retry_does_not_retry_non_transient_errors():
    @gemini_retry
    def always_fails():
        raise ValueError("a real bug, not a transient failure")

    with pytest.raises(ValueError):
        always_fails()


def test_gemini_retry_retries_a_google_api_error_503(mocker):
    """Regression test for a real bug found live during the answer-quality
    eval run (eval/run_eval.py): a transient 503 from Gemini surfaces as
    langchain_google_genai.chat_models.GoogleAPIError, which is NOT a
    GoogleGenerativeAIError (a different, older exception class) — so it
    used to skip retry entirely and fail the whole call on one transient
    blip. GoogleAPIError (like every current langchain-google-genai
    provider error) IS a langchain_core.exceptions.ModelError, which
    _is_retryable now checks for.
    """
    from langchain_google_genai.chat_models import GoogleAPIError

    call_count = {"n": 0}
    response_json = {"error": {"code": 503, "status": "UNAVAILABLE", "message": "This model is currently experiencing high demand."}}

    @gemini_retry
    def flaky():
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise GoogleAPIError(503, response_json)
        return "ok"

    recorded_sleeps = []
    mocker.patch.object(flaky.retry, "sleep", side_effect=recorded_sleeps.append)

    result = flaky()

    assert result == "ok"
    assert len(recorded_sleeps) == 1  # fell back to exponential backoff — a 503 carries no retryDelay


def _overloaded_503():
    from langchain_google_genai.chat_models import GoogleAPIError

    return GoogleAPIError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "This model is currently experiencing high demand."}})


def test_a_persistent_503_is_attempted_twice_not_three_times_with_a_fixed_pause(mocker):
    """Google charges every 503'd request to the daily quota, so the old 3
    attempts per overloaded call cost 3 units; now one retry (2 attempts).
    """
    calls = []

    @gemini_retry
    def overloaded():
        calls.append(1)
        raise _overloaded_503()

    sleeps = []
    mocker.patch.object(overloaded.retry, "sleep", side_effect=sleeps.append)

    with pytest.raises(type(_overloaded_503())):
        overloaded()

    assert len(calls) == 2
    assert sleeps == [5]  # the fixed pause, not the 1s exponential floor


def test_other_transient_errors_still_get_three_attempts(mocker):
    calls = []

    @gemini_retry
    def flaky():
        calls.append(1)
        raise ConnectionError("network blip")

    mocker.patch.object(flaky.retry, "sleep")

    with pytest.raises(ConnectionError):
        flaky()

    assert len(calls) == 3


def test_a_503_that_clears_on_the_retry_succeeds(mocker):
    calls = []

    @gemini_retry
    def recovers():
        calls.append(1)
        if len(calls) == 1:
            raise _overloaded_503()
        return "ok"

    mocker.patch.object(recovers.retry, "sleep")
    assert recovers() == "ok"
    assert len(calls) == 2
