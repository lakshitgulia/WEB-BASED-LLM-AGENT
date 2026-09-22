"""Structural tests for the Phase 8 LLM gateway's Router construction
(app/llm_gateway/router_config.py). No live calls.

The Router owns only Groq/OpenRouter/Hugging Face as of the 2026-09-22
"option (c)" decision — Gemini is deliberately excluded (see
app/llm_gateway/dispatch.py, tested in test_dispatch.py).
"""

from litellm import Router

from app.config import Settings
from app.llm_gateway.router_config import GROQ_MODEL, HUGGINGFACE_MODEL, OPENROUTER_MODEL, build_model_list, build_router


def _settings(**overrides):
    return Settings(_env_file=None, **overrides)


def _patch(mocker, settings):
    mocker.patch("app.llm_gateway.router_config.get_settings", return_value=settings)


def test_gemini_never_produces_a_model_list_entry_even_when_keys_are_configured(mocker):
    settings = _settings(GOOGLE_API_KEY="g1", GEMINI_API_KEY_2="g2", GEMINI_API_KEY_3="g3")
    _patch(mocker, settings)

    model_list = build_model_list()

    assert model_list == []  # no Groq/OpenRouter/HF keys either — and critically, no "smart"/Gemini entries at all
    assert not any(e["model_name"] == "smart" for e in model_list)


def test_a_provider_with_no_key_configured_is_left_out_entirely(mocker):
    _patch(mocker, _settings(GROQ_API_KEY="real-groq-key"))  # no OpenRouter/HF keys

    model_list = build_model_list()

    assert {e["model_name"] for e in model_list} == {"fast"}


def test_groq_entry_uses_the_corrected_model_string_and_the_configured_key(mocker):
    _patch(mocker, _settings(GROQ_API_KEY="real-groq-key"))

    fast = [e for e in build_model_list() if e["model_name"] == "fast"]

    assert len(fast) == 1
    assert fast[0]["litellm_params"]["model"] == GROQ_MODEL == "groq/openai/gpt-oss-20b"
    assert fast[0]["litellm_params"]["api_key"] == "real-groq-key"


def test_openrouter_and_huggingface_both_land_in_the_fallback_tier(mocker):
    _patch(mocker, _settings(OPENROUTER_API_KEY="or-key", HUGGINGFACE_API_KEY="hf-key"))

    fallback = [e for e in build_model_list() if e["model_name"] == "fallback"]

    assert len(fallback) == 2
    models = {e["litellm_params"]["model"] for e in fallback}
    assert models == {OPENROUTER_MODEL, HUGGINGFACE_MODEL}
    assert OPENROUTER_MODEL == "openrouter/nvidia/nemotron-3-super-120b-a12b:free"
    assert HUGGINGFACE_MODEL == "huggingface/meta-llama/Llama-3.1-8B-Instruct"


def test_build_router_wires_the_fast_to_fallback_cascade_only(mocker):
    settings = _settings(GROQ_API_KEY="g2", OPENROUTER_API_KEY="g3", HUGGINGFACE_API_KEY="g4")
    _patch(mocker, settings)

    router = build_router()

    assert isinstance(router, Router)
    assert router.routing_strategy == "usage-based-routing-v2"
    assert router.fallbacks == [{"fast": ["fallback"]}]  # no "smart" cascade — Gemini isn't in this Router at all
    model_names = {m["model_name"] for m in router.get_model_list()}
    assert model_names == {"fast", "fallback"}


def test_build_router_reflects_settings_freshly_each_call_not_cached(mocker):
    _patch(mocker, _settings(GROQ_API_KEY="g1"))
    assert len(build_model_list()) == 1

    _patch(mocker, _settings(GROQ_API_KEY="g1", OPENROUTER_API_KEY="g2"))
    assert len(build_model_list()) == 2  # not stuck at the first call's result
