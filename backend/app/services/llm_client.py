from app.config import get_settings
from app.core.retry import gemini_retry
from app.services.gemini_key_pool import get_key_pool


def build_gemini_chat_client(api_key: str):
    """A plain (unstructured) ChatGoogleGenerativeAI for one specific key.
    Shared by _PooledStructuredLLM below (which adds .with_structured_output
    on top) and app/llm_gateway/dispatch.py's Gemini-first step (Phase 8,
    used as-is, unstructured) — one place for the SDK-retry footgun fix.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    # max_retries=1 = one attempt, no SDK-internal retry (it defaults
    # to 6 and silently re-sends 429/5xx, requests no counter sees).
    # Retries belong to tenacity in invoke_structured, where the pool
    # counts each one.
    return ChatGoogleGenerativeAI(model=get_settings().GENERATION_MODEL, google_api_key=api_key, max_retries=1)


class _PooledStructuredLLM:
    """A structured-output Gemini runnable whose API key is chosen per call by
    the key pool (app/services/gemini_key_pool.py) — which also counts the
    request against that key's daily budget and falls back to the next key on
    a daily-quota 429. This class only knows how to build a client for a key.
    """

    def __init__(self, schema):
        self._schema = schema
        self._clients = {}  # api_key -> structured client, built lazily

    def _client_for(self, api_key: str):
        if api_key not in self._clients:
            self._clients[api_key] = build_gemini_chat_client(api_key).with_structured_output(self._schema)
        return self._clients[api_key]

    def invoke(self, prompt):
        return get_key_pool().call(lambda api_key: self._client_for(api_key).invoke(prompt)).value


def ensure_generation_capacity() -> None:
    """Fail fast, before spending Tavily/embedding quota on a turn whose
    final generation call could not happen anyway.
    """
    get_key_pool().ensure_capacity()


def build_structured_llm(schema):
    """A Gemini runnable (Settings.GENERATION_MODEL) constrained to the given
    Pydantic schema via structured output. Shared by every service that needs
    a structured Gemini call (generation, query contextualization, the eval
    judge), so the model wiring lives in one place and the key wiring in the
    key pool.

    Quota-gated here, not in the callers: a caller that injects a fake llm
    for testing never reaches this function at all, so it never touches the
    quota gate either — exactly right, since no real quota is at risk then.
    """
    return _PooledStructuredLLM(schema)


@gemini_retry
def invoke_structured(structured_llm, prompt: str):
    """Invoke a structured-output LLM with retry: waits the server's exact
    retryDelay on a 429, normal exponential backoff for other transient
    errors.
    """
    return structured_llm.invoke(prompt)
