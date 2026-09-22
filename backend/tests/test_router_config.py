"""Structural tests for the Phase 8 LLM gateway's Router construction
(app/llm_gateway/router_config.py). No live calls — Gemini is deliberately
never called live through this module (see its docstring); these tests only
prove the model_list/Router are built correctly from settings.
"""

from litellm import Router

from app.config import Settings
from app.llm_gateway.router_config import GROQ_MODEL, HUGGINGFACE_MODEL, OPENROUTER_MODEL, build_model_list, build_router


def _settings(**overrides):
    return Settings(_env_file=None, **overrides)


def _patch(mocker, settings):
    mocker.patch("app.llm_gateway.router_config.get_settings", return_value=settings)


def test_every_configured_gemini_key_gets_its_own_smart_entry(mocker):
    settings = _settings(GOOGLE_API_KEY="g1", GEMINI_API_KEY_2="g2", GEMINI_API_KEY_3="g3", GENERATION_MODEL="gemini-3.6-flash")
    _patch(mocker, settings)

    smart = [e for e in build_model_list() if e["model_name"] == "smart"]

    assert len(smart) == 3
    assert [e["litellm_params"]["api_key"] for e in smart] == ["g1", "g2", "g3"]
    assert all(e["litellm_params"]["model"] == "gemini/gemini-3.6-flash" for e in smart)


def test_a_provider_with_no_key_configured_is_left_out_entirely(mocker):
    settings = _settings(GOOGLE_API_KEY="g1")  # no Groq/OpenRouter/HF keys
    _patch(mocker, settings)

    model_list = build_model_list()

    names = {e["model_name"] for e in model_list}
    assert names == {"smart"}  # only the one Gemini key produced an entry


def test_groq_entry_uses_the_corrected_model_string_and_the_configured_key(mocker):
    settings = _settings(GOOGLE_API_KEY="g1", GROQ_API_KEY="real-groq-key")
    _patch(mocker, settings)

    fast = [e for e in build_model_list() if e["model_name"] == "fast"]

    assert len(fast) == 1
    assert fast[0]["litellm_params"]["model"] == GROQ_MODEL == "groq/openai/gpt-oss-20b"
    assert fast[0]["litellm_params"]["api_key"] == "real-groq-key"


def test_openrouter_and_huggingface_both_land_in_the_fallback_tier(mocker):
    settings = _settings(GOOGLE_API_KEY="g1", OPENROUTER_API_KEY="or-key", HUGGINGFACE_API_KEY="hf-key")
    _patch(mocker, settings)

    fallback = [e for e in build_model_list() if e["model_name"] == "fallback"]

    assert len(fallback) == 2
    models = {e["litellm_params"]["model"] for e in fallback}
    assert models == {OPENROUTER_MODEL, HUGGINGFACE_MODEL}
    assert OPENROUTER_MODEL == "openrouter/nvidia/nemotron-3-super-120b-a12b:free"
    assert HUGGINGFACE_MODEL == "huggingface/meta-llama/Llama-3.1-8B-Instruct"


def test_build_router_wires_the_three_layer_1_fallback_cascade(mocker):
    settings = _settings(GOOGLE_API_KEY="g1", GROQ_API_KEY="g2", OPENROUTER_API_KEY="g3", HUGGINGFACE_API_KEY="g4")
    _patch(mocker, settings)

    router = build_router()

    assert isinstance(router, Router)
    assert router.routing_strategy == "usage-based-routing-v2"
    assert router.fallbacks == [{"smart": ["fast", "fallback"]}, {"fast": ["fallback"]}]
    model_names = {m["model_name"] for m in router.get_model_list()}
    assert model_names == {"smart", "fast", "fallback"}


def test_build_router_reflects_settings_freshly_each_call_not_cached(mocker):
    _patch(mocker, _settings(GOOGLE_API_KEY="g1"))
    assert len(build_model_list()) == 1

    _patch(mocker, _settings(GOOGLE_API_KEY="g1", GEMINI_API_KEY_2="g2"))
    assert len(build_model_list()) == 2  # not stuck at the first call's result


# --- generate(): the piece that connects tier_selector to the Router --------------------


class _FakeRouter:
    def __init__(self):
        self.calls = []

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        return "fake-response"


def test_generate_picks_the_tier_via_select_tier_and_calls_the_router():
    from app.llm_gateway.router_config import generate

    router = _FakeRouter()
    result = generate("Compare Python and Rust for backend work.", router=router)

    assert result == "fake-response"
    assert len(router.calls) == 1
    assert router.calls[0]["model"] == "smart"  # "compare" is a smart-tier keyword
    assert router.calls[0]["messages"] == [{"role": "user", "content": "Compare Python and Rust for backend work."}]


def test_generate_passes_extra_completion_kwargs_through():
    from app.llm_gateway.router_config import generate

    router = _FakeRouter()
    generate("What is water?", router=router, max_tokens=5, temperature=0.1)

    assert router.calls[0]["model"] == "fast"  # "what is" is a fast-tier keyword
    assert router.calls[0]["max_tokens"] == 5
    assert router.calls[0]["temperature"] == 0.1


def test_generate_builds_its_own_router_when_none_is_given(mocker):
    from app.llm_gateway import router_config

    fake = _FakeRouter()
    mocker.patch.object(router_config, "build_router", return_value=fake)

    router_config.generate("What is X?")

    assert len(fake.calls) == 1
