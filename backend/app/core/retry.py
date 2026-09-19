from langchain_core.exceptions import ModelError
from langchain_google_genai._common import GoogleGenerativeAIError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


def _iter_error_detail_items(error: BaseException):
    """Yield every entry of a Gemini error's structured `details` list — e.g.
    the RetryInfo / QuotaFailure entries of a 429 body. langchain_google_genai
    wraps the underlying google.genai error as `... from e`, so the structured
    `.details` dict lives on the *cause*, not the exception a caller sees;
    this walks the __cause__ chain to find it.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        details = getattr(current, "details", None)
        if isinstance(details, dict):
            error_body = details.get("error", details)
            for item in error_body.get("details", []) or []:
                if isinstance(item, dict):
                    yield item
        current = current.__cause__


def extract_retry_delay_seconds(error: BaseException) -> float | None:
    """Pull the server-specified retryDelay out of a Gemini 429's structured
    RetryInfo entry (e.g. `{'@type': '...RetryInfo', 'retryDelay': '38s'}`)
    rather than guessing from the message string. Returns None for anything
    without one (network errors, timeouts, etc.), which the caller should
    treat as "fall back to normal exponential backoff".
    """
    for item in _iter_error_detail_items(error):
        if str(item.get("@type", "")).endswith("RetryInfo"):
            delay = item.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                try:
                    return float(delay[:-1])
                except ValueError:
                    pass
    return None


def is_daily_quota_error(error: BaseException) -> bool:
    """True for a 429 whose QuotaFailure names a PER-DAY quota (e.g. quotaId
    "GenerateRequestsPerDayPerProjectPerModel-FreeTier", seen live on
    2026-09-17). Retrying one is pointless — the wait is hours, not the
    seconds its RetryInfo claims — so callers surface it instead.
    """
    return any(
        "PerDay" in str(violation.get("quotaId", ""))
        for item in _iter_error_detail_items(error)
        if str(item.get("@type", "")).endswith("QuotaFailure")
        for violation in item.get("violations", []) or []
        if isinstance(violation, dict)
    )


def _wait_for_gemini_retry_delay(retry_state):
    exception = retry_state.outcome.exception()
    delay = extract_retry_delay_seconds(exception)
    if delay is not None:
        return delay
    return wait_exponential(multiplier=1, min=1, max=10)(retry_state)


def _is_retryable(error: BaseException) -> bool:
    # ModelError is langchain_core's real common base for every provider
    # error the currently-installed langchain-google-genai raises
    # (GoogleAPIError for 5xx, GoogleRateLimitError for 429, etc. — all
    # verified subclasses). GoogleGenerativeAIError (from ._common) is an
    # older, unrelated exception type kept for backward compatibility in
    # case any code path still raises it directly. Found live: a real
    # transient 503 during the answer-quality eval (eval/run_eval.py) was
    # NOT retried before this fix, because it surfaced as GoogleAPIError,
    # which was never an instance of the previously-caught
    # GoogleGenerativeAIError.
    return isinstance(error, (ModelError, GoogleGenerativeAIError, ConnectionError, TimeoutError))


# Shared retry policy for Gemini calls (embedding + generation): wait
# exactly the server-specified retryDelay for a 429, normal exponential
# backoff for anything else retryable (network errors, timeouts).
gemini_retry = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=_wait_for_gemini_retry_delay,
    retry=retry_if_exception(_is_retryable),
)
