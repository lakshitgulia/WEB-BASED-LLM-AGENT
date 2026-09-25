from google.genai.errors import ServerError
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAuthenticationError,
    ModelError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
)
from langchain_google_genai._common import GoogleGenerativeAIError
from tenacity import retry, retry_if_exception, wait_exponential

# Client-side errors that retrying can never fix: a bad request, a bad/missing
# key, no permission, a model name that doesn't exist, or a prompt too long
# for the context window. Confirmed live 2026-09-25: an invalid API key
# surfaces as GoogleInvalidRequestError (-> ModelInvalidRequestError), which
# _is_retryable's own ModelError check below would otherwise retry 3 times
# for nothing before failing anyway.
_PERMANENT_MODEL_ERRORS = (
    ModelAuthenticationError,
    ModelPermissionDeniedError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ContextOverflowError,
)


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


def daily_quota_id(error: BaseException) -> str | None:
    """The PER-DAY quotaId a 429's QuotaFailure names (e.g.
    "GenerateRequestsPerDayPerProjectPerModel-FreeTier", seen live on
    2026-09-17), or None if it names none.
    """
    for item in _iter_error_detail_items(error):
        if not str(item.get("@type", "")).endswith("QuotaFailure"):
            continue
        for violation in item.get("violations", []) or []:
            if isinstance(violation, dict) and "PerDay" in str(violation.get("quotaId", "")):
                return str(violation["quotaId"])
    return None


def is_daily_quota_error(error: BaseException) -> bool:
    """True for a 429 naming a per-day quota. Retrying one is pointless — the
    wait is hours, not the seconds its RetryInfo claims — so callers surface
    it instead.
    """
    return daily_quota_id(error) is not None


_MAX_ATTEMPTS = 3

# A 5xx ("503: this model is currently experiencing high demand") is retried
# ONCE, not twice: Google charges every request it answers with a 503 against
# the daily quota (observed 2026-09-20: 11 served + 9 such 503s exhausted a
# key's 20/day), so each retry during an overload costs a real unit — three
# attempts per overloaded call ate half of a key's day. Since a retry is now
# worth a unit, it waits a fixed 5s rather than 1s to give the spike a
# chance to pass.
_MAX_ATTEMPTS_ON_SERVER_ERROR = 2
_SERVER_ERROR_BACKOFF_SECONDS = 5


def _wait_for_gemini_retry_delay(retry_state):
    exception = retry_state.outcome.exception()
    delay = extract_retry_delay_seconds(exception)
    if delay is not None:
        return delay
    if isinstance(exception, ServerError):
        return _SERVER_ERROR_BACKOFF_SECONDS
    return wait_exponential(multiplier=1, min=1, max=10)(retry_state)


def _stop_retrying(retry_state) -> bool:
    limit = _MAX_ATTEMPTS_ON_SERVER_ERROR if isinstance(retry_state.outcome.exception(), ServerError) else _MAX_ATTEMPTS
    return retry_state.attempt_number >= limit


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
    if is_daily_quota_error(error):
        # Its RetryInfo claims seconds (59s on a real embedding one,
        # 2026-09-24) but the real wait is until midnight Pacific: retrying
        # only stalls the turn before it fails anyway.
        return False
    if isinstance(error, _PERMANENT_MODEL_ERRORS):
        # A bad request, key, permission, model name, or an over-length
        # prompt never succeeds on retry -- confirmed live 2026-09-25, an
        # invalid key was retried 3 times for nothing before failing anyway.
        return False
    return isinstance(error, (ModelError, GoogleGenerativeAIError, ConnectionError, TimeoutError))


# Shared retry policy for Gemini calls (embedding + generation): wait
# exactly the server-specified retryDelay for a 429, a fixed pause for a 5xx
# (which gets one retry, see above), normal exponential backoff for anything
# else retryable (network errors, timeouts); up to 3 attempts otherwise.
gemini_retry = retry(
    reraise=True,
    stop=_stop_retrying,
    wait=_wait_for_gemini_retry_delay,
    retry=retry_if_exception(_is_retryable),
)
