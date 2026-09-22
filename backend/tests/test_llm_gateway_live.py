"""Live connectivity tests for the Phase 8 LLM gateway (DPR §6). Each test
makes ONE real call to exactly one provider, through the exact model string
app/llm_gateway/router_config.py uses, and asserts a valid response comes
back — proving that provider is correctly wired, independent of the
Router's own load-balancing/fallback logic (which could otherwise mask a
broken provider by silently routing around it to a working one).

Gemini is deliberately NOT called live here — see router_config.py's module
docstring: a call through this new, unaccounted-for path would bypass
gemini_key_pool.py's Redis quota tracking and desync it from the real
provider state, the same failure mode this project spent the past week
fixing. Gemini's wiring is checked structurally only, in
test_router_config.py (no live call, no quota spent).

Opt-in only (`pytest -m live`); each test individually skips if its
provider's key isn't configured, so a partial-key `.env` degrades
gracefully instead of failing tests for providers nobody set up.
"""

import litellm
import pytest

from app.config import get_settings
from app.llm_gateway.router_config import GROQ_MODEL, HUGGINGFACE_MODEL, OPENROUTER_MODEL

pytestmark = pytest.mark.live


def _reply_text(response) -> str:
    return response.choices[0].message.content


@pytest.mark.skipif(not get_settings().GROQ_API_KEY, reason="requires a real GROQ_API_KEY")
def test_groq_is_reachable_through_the_gateways_model_string():
    # openai/gpt-oss-20b is a reasoning model: it spends completion tokens on
    # hidden reasoning before any visible text, so a small max_tokens can hit
    # finish_reason="length" with empty content (observed 2026-09-22 at 10) —
    # not a wiring failure, just needs headroom for the reasoning pass.
    response = litellm.completion(
        model=GROQ_MODEL,
        api_key=get_settings().GROQ_API_KEY,
        messages=[{"role": "user", "content": "Reply with exactly the single word: pong"}],
        max_tokens=60,
    )
    assert "pong" in _reply_text(response).lower()


@pytest.mark.skipif(not get_settings().OPENROUTER_API_KEY, reason="requires a real OPENROUTER_API_KEY")
def test_openrouter_is_reachable_through_the_gateways_model_string():
    response = litellm.completion(
        model=OPENROUTER_MODEL,
        api_key=get_settings().OPENROUTER_API_KEY,
        messages=[{"role": "user", "content": "Reply with exactly the single word: pong"}],
        max_tokens=10,
    )
    # A non-empty real reply is the bar here, not the exact word: this model
    # was observed (2026-09-22) sometimes narrating its reasoning before
    # answering, which is a model-quality quirk, not a wiring failure.
    assert _reply_text(response)


@pytest.mark.skipif(not get_settings().HUGGINGFACE_API_KEY, reason="requires a real HUGGINGFACE_API_KEY")
def test_huggingface_is_reachable_through_the_gateways_model_string():
    response = litellm.completion(
        model=HUGGINGFACE_MODEL,
        api_key=get_settings().HUGGINGFACE_API_KEY,
        messages=[{"role": "user", "content": "Reply with exactly the single word: pong"}],
        max_tokens=10,
    )
    assert _reply_text(response)
