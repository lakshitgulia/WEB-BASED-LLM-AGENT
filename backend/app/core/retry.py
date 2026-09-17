from langchain_core.exceptions import ModelError
from langchain_google_genai._common import GoogleGenerativeAIError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


def extract_retry_delay_seconds(error: BaseException) -> float | None:
    """Pull the server-specified retryDelay out of a Gemini 429's structured
    error body — e.g. the RetryInfo entry
    `{'@type': '...RetryInfo', 'retryDelay': '38s'}` we've seen firsthand in
    this project's own 429s — rather than guessing from the message string.

    langchain_google_genai wraps the underlying google.genai ClientError as
    `GoogleGenerativeAIError(msg) from e`, so the structured `.details` dict
    lives on the *cause*, not the exception tenacity actually sees; this
    walks the __cause__ chain to find it. Returns None for anything without
    one (network errors, timeouts, etc.), which the caller should treat as
    "fall back to normal exponential backoff".
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        details = getattr(current, "details", None)
        if isinstance(details, dict):
            error_body = details.get("error", details)
            for item in error_body.get("details", []) or []:
                if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
                    delay = item.get("retryDelay")
                    if isinstance(delay, str) and delay.endswith("s"):
                        try:
                            return float(delay[:-1])
                        except ValueError:
                            pass
        current = current.__cause__
    return None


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
