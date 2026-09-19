from app.config import get_settings
from app.core import rate_limiter
from app.core.retry import gemini_retry, is_daily_quota_error

_GENERATION_QUOTA_NAME = "generation"


class _QuotaGatedLLM:
    """Wraps a structured Gemini runnable so every generateContent REQUEST —
    including each tenacity retry, since invoke_structured re-invokes this —
    is counted against the per-day budget (DPR §6: 20/day/project on the
    free tier). A call over budget raises DailyQuotaExceeded *before* touching
    the API; if Google itself reports the daily quota spent while our counter
    thought there was room, that's recorded and surfaced the same way rather
    than being retried.
    """

    def __init__(self, inner):
        self._inner = inner

    def invoke(self, prompt):
        limit = get_settings().GENERATION_QUOTA_PER_DAY
        rate_limiter.consume_daily(_GENERATION_QUOTA_NAME, limit)
        try:
            return self._inner.invoke(prompt)
        except Exception as exc:
            if is_daily_quota_error(exc):
                rate_limiter.mark_daily_exhausted(_GENERATION_QUOTA_NAME, limit)
                raise rate_limiter.DailyQuotaExceeded.until_reset(_GENERATION_QUOTA_NAME, limit) from exc
            raise


def ensure_generation_capacity() -> None:
    """Fail fast, before spending Tavily/embedding quota on a turn whose
    final generation call could not happen anyway.
    """
    settings = get_settings()
    if rate_limiter.daily_remaining(_GENERATION_QUOTA_NAME, settings.GENERATION_QUOTA_PER_DAY) <= 0:
        raise rate_limiter.DailyQuotaExceeded.until_reset(_GENERATION_QUOTA_NAME, settings.GENERATION_QUOTA_PER_DAY)


def build_structured_llm(schema):
    """Build a ChatGoogleGenerativeAI bound to Settings.GENERATION_MODEL,
    constrained to the given Pydantic schema via structured output. Shared
    by every service that needs a structured Gemini call (generation,
    query contextualization) so the model/API-key wiring — and the quota
    gate below — lives in one place.

    Quota-gated here, not in the callers: a caller that injects a fake llm
    for testing never reaches this function at all, so it never touches the
    quota gate either — exactly right, since no real quota is at risk then.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = get_settings()
    # max_retries=1 = one attempt, no SDK-internal retry (it defaults to 6 and
    # silently re-sends 429/5xx). Retries belong to tenacity in
    # invoke_structured, where the quota gate counts each one.
    llm = ChatGoogleGenerativeAI(model=settings.GENERATION_MODEL, google_api_key=settings.GOOGLE_API_KEY, max_retries=1)
    return _QuotaGatedLLM(llm.with_structured_output(schema))


@gemini_retry
def invoke_structured(structured_llm, prompt: str):
    """Invoke a structured-output LLM with retry: waits the server's exact
    retryDelay on a 429, normal exponential backoff for other transient
    errors.
    """
    return structured_llm.invoke(prompt)
