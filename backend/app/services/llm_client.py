from app.config import get_settings
from app.core.retry import gemini_retry


def build_structured_llm(schema):
    """Build a ChatGoogleGenerativeAI bound to Settings.GENERATION_MODEL,
    constrained to the given Pydantic schema via structured output. Shared
    by every service that needs a structured Gemini call (generation,
    query contextualization) so the model/API-key wiring — and the quota
    gate below — lives in one place.

    Rate-limited here, not in the callers: a caller that injects a fake
    llm/embeddings for testing never reaches this function at all, so it
    never touches the quota gate either — exactly right, since no real
    quota is at risk in that case.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    from app.core import rate_limiter

    settings = get_settings()
    rate_limiter.acquire_slot("generation", settings.GENERATION_QUOTA_PER_MINUTE)
    llm = ChatGoogleGenerativeAI(model=settings.GENERATION_MODEL, google_api_key=settings.GOOGLE_API_KEY)
    return llm.with_structured_output(schema)


@gemini_retry
def invoke_structured(structured_llm, prompt: str):
    """Invoke a structured-output LLM with retry: waits the server's exact
    retryDelay on a 429, normal exponential backoff for other transient
    errors.
    """
    return structured_llm.invoke(prompt)
