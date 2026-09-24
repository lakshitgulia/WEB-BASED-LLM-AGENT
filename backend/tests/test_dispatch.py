"""Tests for the Gemini-first dispatch layer (app/llm_gateway/dispatch.py,
DPR §6 "option (c)", decided 2026-09-22). No live calls, no key required.
"""

import pytest

from app.core.rate_limiter import DailyQuotaExceeded
from app.llm_gateway import dispatch
from app.schemas import IntentClassification
from app.services.gemini_key_pool import Served


class _FakeResponse:
    """Minimal stand-in for a litellm ModelResponse — dispatch.py reads
    .model (which provider/model actually served the request).
    """

    def __init__(self, model="fake-fallback-model"):
        self.model = model

    def __eq__(self, other):
        return isinstance(other, _FakeResponse) and self.model == other.model


class _FakeRouter:
    def __init__(self):
        self.calls = []

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse()


# --- generate(): the smart/fast split -----------------------------------------------------


def test_a_smart_prompt_that_gemini_answers_never_touches_the_router(mocker):
    mocker.patch.object(dispatch, "_call_gemini", return_value="gemini-answer")
    router = _FakeRouter()

    result = dispatch.generate("Compare Python and Rust for backend work.", router=router)

    assert result == "gemini-answer"
    assert router.calls == []  # the Router is never even asked -- Gemini alone served it


def test_a_smart_prompt_falls_through_to_the_routers_fast_tier_when_every_gemini_key_is_exhausted(mocker):
    mocker.patch.object(dispatch, "_call_gemini", side_effect=DailyQuotaExceeded.until_reset("generation", 100))
    router = _FakeRouter()

    result = dispatch.generate("Compare Python and Rust for backend work.", router=router)

    assert result == _FakeResponse()
    assert len(router.calls) == 1
    assert router.calls[0]["model"] == "fast"  # never "smart" -- that tier does not exist in this Router


def test_a_smart_prompt_falls_through_on_any_other_gemini_failure_that_survives_its_own_retries(mocker):
    """core.retry.gemini_retry already retried everything retryable inside
    _call_gemini; whatever exception reaches generate() means Gemini did
    not answer this turn, for whatever specific reason -- always fall
    through, not just on DailyQuotaExceeded.
    """
    mocker.patch.object(dispatch, "_call_gemini", side_effect=RuntimeError("every retry exhausted"))
    router = _FakeRouter()

    result = dispatch.generate("Compare Python and Rust for backend work.", router=router)

    assert result == _FakeResponse()


def test_a_fast_prompt_skips_gemini_entirely(mocker):
    gemini = mocker.patch.object(dispatch, "_call_gemini")
    router = _FakeRouter()

    result = dispatch.generate("What is water?", router=router)

    assert result == _FakeResponse()
    gemini.assert_not_called()  # a "fast"-scored prompt never even tries Gemini
    assert router.calls[0]["model"] == "fast"


def test_generate_builds_its_own_router_when_none_is_given(mocker):
    fake = _FakeRouter()
    mocker.patch.object(dispatch, "build_router", return_value=fake)
    mocker.patch.object(dispatch, "_call_gemini", side_effect=RuntimeError("exhausted"))

    dispatch.generate("Compare X and Y in depth.")

    assert len(fake.calls) == 1


def test_generate_passes_extra_completion_kwargs_through_to_the_router(mocker):
    mocker.patch.object(dispatch, "_call_gemini", side_effect=RuntimeError("exhausted"))
    router = _FakeRouter()

    dispatch.generate("Compare X and Y in depth.", router=router, max_tokens=5, temperature=0.1)

    assert router.calls[0]["max_tokens"] == 5
    assert router.calls[0]["temperature"] == 0.1


# --- generate_structured_router_only(): the intent classifier's Gemini-skipping entry point ----


class _FakeStructuredResponse:
    """Minimal stand-in for a litellm ModelResponse carrying JSON content in
    its message, as _call_router_structured expects to parse.
    """

    def __init__(self, content: str, model: str = "fake-router-model"):
        self.choices = [type("Choice", (), {"message": type("Message", (), {"content": content})()})()]
        self.model = model


_FAKE_DEPLOYMENTS = ("groq/fake-groq", "openrouter/fake-openrouter:free", "huggingface/fake-hf")


class _FakeStructuredRouter:
    """A Router over three fake fallback deployments, in the real
    Groq -> OpenRouter -> HF order. `replies` maps a deployment's model to
    the content it returns, or an exception it raises; by default only the
    first deployment has a reply (calling any other is a test failure).
    """

    def __init__(self, content: str | None = None, replies: dict | None = None):
        self._replies = replies if replies is not None else {_FAKE_DEPLOYMENTS[0]: content}
        self.model_list = [{"model_name": "fast", "litellm_params": {"model": m}} for m in _FAKE_DEPLOYMENTS]
        self.calls = []

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        reply = self._replies[kwargs["model"]]
        if isinstance(reply, Exception):
            raise reply
        return _FakeStructuredResponse(reply, model=kwargs["model"])


def test_generate_structured_router_only_never_calls_gemini_even_for_a_gemini_eligible_prompt(mocker):
    """The single most important behavioral guarantee of this workstream
    (DPR §20.6: "Gemini deliberately skipped to conserve daily quota").
    Uses a prompt that select_tier() would classify "smart" (Gemini-
    eligible under generate()/generate_structured()) to prove the skip is
    unconditional, not just a side effect of tier scoring never firing.
    """
    gemini_call = mocker.patch.object(dispatch, "_call_gemini")
    build_structured_llm = mocker.patch.object(dispatch, "build_structured_llm")
    invoke_structured = mocker.patch.object(dispatch, "invoke_structured")
    router = _FakeStructuredRouter('{"intent": "doc_only"}')

    smart_prompt = "Compare and analyze the differences, citing sources -- why do they differ?"
    assert dispatch.select_tier(smart_prompt) == "smart"  # would try Gemini first under generate_structured()

    result = dispatch.generate_structured_router_only(smart_prompt, IntentClassification, router=router)

    assert result == IntentClassification(intent="doc_only")
    gemini_call.assert_not_called()
    build_structured_llm.assert_not_called()
    invoke_structured.assert_not_called()
    assert len(router.calls) == 1
    assert router.calls[0]["model"] == _FAKE_DEPLOYMENTS[0]
    assert router.calls[0]["specific_deployment"] is True


def test_generate_structured_router_only_parses_and_validates_the_routers_json_reply():
    router = _FakeStructuredRouter('{"intent": "ambiguous"}')

    result = dispatch.generate_structured_router_only("some prompt", IntentClassification, router=router)

    assert result.intent == "ambiguous"


def test_generate_structured_router_only_builds_its_own_router_when_none_is_given(mocker):
    fake = _FakeStructuredRouter('{"intent": "web_only"}')
    mocker.patch.object(dispatch, "build_router", return_value=fake)

    result = dispatch.generate_structured_router_only("some prompt", IntentClassification)

    assert result.intent == "web_only"
    assert len(fake.calls) == 1


# --- _call_router_structured(): an unusable reply falls through to the next provider ------
# Found live 2026-09-24: Groq answered 200 with EMPTY content, which isn't an
# exception litellm's own fallbacks can see, so the whole turn failed with a
# ValidationError while OpenRouter and Hugging Face were never tried.


def test_an_empty_reply_falls_through_to_the_next_provider():
    groq, openrouter, _hf = _FAKE_DEPLOYMENTS
    router = _FakeStructuredRouter(replies={groq: "", openrouter: '{"intent": "doc_only"}'})

    result = dispatch.generate_structured_router_only("some prompt", IntentClassification, router=router)

    assert result.intent == "doc_only"
    assert [c["model"] for c in router.calls] == [groq, openrouter]


def test_a_none_reply_falls_through_to_the_next_provider():
    groq, openrouter, _hf = _FAKE_DEPLOYMENTS
    router = _FakeStructuredRouter(replies={groq: None, openrouter: '{"intent": "doc_only"}'})

    result = dispatch.generate_structured_router_only("some prompt", IntentClassification, router=router)

    assert result.intent == "doc_only"


def test_a_reply_that_fails_schema_validation_falls_through_to_the_next_provider():
    groq, openrouter, hf = _FAKE_DEPLOYMENTS
    router = _FakeStructuredRouter(replies={
        groq: '{"intent": "doc_only"',  # truncated mid-JSON
        openrouter: '{"intent": "not-a-real-intent"}',  # valid JSON, wrong schema
        hf: '{"intent": "both"}',
    })

    result = dispatch.generate_structured_router_only("some prompt", IntentClassification, router=router)

    assert result.intent == "both"
    assert [c["model"] for c in router.calls] == [groq, openrouter, hf]


def test_a_provider_api_error_falls_through_to_the_next_provider():
    groq, openrouter, _hf = _FAKE_DEPLOYMENTS
    router = _FakeStructuredRouter(replies={groq: RuntimeError("429 rate limited"), openrouter: '{"intent": "web_only"}'})

    result = dispatch.generate_structured_router_only("some prompt", IntentClassification, router=router)

    assert result.intent == "web_only"


def test_when_every_provider_fails_the_last_error_is_raised_after_trying_each_once():
    groq, openrouter, hf = _FAKE_DEPLOYMENTS
    router = _FakeStructuredRouter(replies={groq: "", openrouter: RuntimeError("503"), hf: RuntimeError("hf down")})

    with pytest.raises(RuntimeError, match="hf down"):
        dispatch.generate_structured_router_only("some prompt", IntentClassification, router=router)

    assert [c["model"] for c in router.calls] == [groq, openrouter, hf]


def test_no_configured_provider_raises_a_clear_error():
    router = _FakeStructuredRouter(replies={})
    router.model_list = []

    with pytest.raises(RuntimeError, match="No fallback provider configured"):
        dispatch.generate_structured_router_only("some prompt", IntentClassification, router=router)


# --- generate_structured(): the degraded-Gemini window ------------------------------------
# Measured 2026-09-24: while Gemini was answering 503 "high demand", every
# generation call spent 8.4-12.6s on Gemini (attempt, 5s pause, attempt) before
# the Router answered. After one 5xx, calls skip Gemini for 90s.


def _overloaded_503():
    from langchain_google_genai.chat_models import GoogleAPIError

    return GoogleAPIError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "This model is currently experiencing high demand."}})


def _gemini(mocker, side_effect=None, return_value=None):
    mocker.patch.object(dispatch, "build_structured_llm")
    return mocker.patch.object(dispatch, "invoke_structured", side_effect=side_effect, return_value=return_value)


def test_a_gemini_503_marks_gemini_degraded_for_90_seconds_and_falls_through(mocker):
    from app.core import cache

    redis = cache.get_redis_client()
    setex = mocker.spy(redis, "setex")
    _gemini(mocker, side_effect=_overloaded_503())
    router = _FakeStructuredRouter('{"intent": "web_only"}')

    result = dispatch.generate_structured("some prompt", IntentClassification, router=router)

    assert result.intent == "web_only"
    setex.assert_called_once_with("gemini:degraded", 90, "1")


def test_while_degraded_gemini_is_skipped_entirely(mocker):
    gemini = _gemini(mocker, side_effect=_overloaded_503())
    first = _FakeStructuredRouter('{"intent": "web_only"}')
    dispatch.generate_structured("first prompt", IntentClassification, router=first)
    assert gemini.call_count == 1

    second = _FakeStructuredRouter('{"intent": "doc_only"}')
    result = dispatch.generate_structured("second prompt", IntentClassification, router=second)

    assert result.intent == "doc_only"
    assert gemini.call_count == 1  # not tried again inside the window
    assert len(second.calls) == 1


@pytest.mark.parametrize(
    "error",
    [DailyQuotaExceeded.until_reset("generation", 100), ValueError("bug"), ConnectionError("blip")],
    ids=["every key spent for the day", "bug", "network"],
)
def test_a_failure_that_is_not_a_5xx_does_not_mark_gemini_degraded(mocker, error):
    gemini = _gemini(mocker, side_effect=error)
    dispatch.generate_structured("p1", IntentClassification, router=_FakeStructuredRouter('{"intent": "web_only"}'))
    dispatch.generate_structured("p2", IntentClassification, router=_FakeStructuredRouter('{"intent": "web_only"}'))

    assert gemini.call_count == 2  # Gemini was still tried on the second call


def test_once_the_window_lapses_gemini_is_tried_again(mocker):
    from app.core import cache

    gemini = _gemini(mocker, side_effect=[_overloaded_503(), IntentClassification(intent="both")])
    dispatch.generate_structured("p1", IntentClassification, router=_FakeStructuredRouter('{"intent": "web_only"}'))

    cache.get_redis_client()._strings.pop("gemini:degraded")  # what Redis's own 90s TTL does

    result = dispatch.generate_structured("p2", IntentClassification, router=_FakeStructuredRouter(replies={}))
    assert result.intent == "both"  # served by Gemini; the Router was never called
    assert gemini.call_count == 2


def _every_backup_fails():
    return _FakeStructuredRouter(replies={model: RuntimeError(f"{model} down") for model in _FAKE_DEPLOYMENTS})


def test_while_degraded_gemini_gets_one_last_resort_call_if_every_backup_fails(mocker):
    from app.core import cache

    cache.get_redis_client().setex("gemini:degraded", 90, "1")
    llm = mocker.Mock()
    llm.invoke.return_value = IntentClassification(intent="both")
    mocker.patch.object(dispatch, "build_structured_llm", return_value=llm)
    retrying_path = mocker.patch.object(dispatch, "invoke_structured")
    router = _every_backup_fails()

    result = dispatch.generate_structured("p", IntentClassification, router=router)

    assert result.intent == "both"
    assert len(router.calls) == 3  # every backup was tried first
    llm.invoke.assert_called_once_with("p")  # then Gemini exactly once...
    retrying_path.assert_not_called()  # ...not through the retry wrapper (no 5s pause, no second attempt)


def test_while_degraded_a_failed_last_resort_fails_the_turn(mocker):
    from app.core import cache

    cache.get_redis_client().setex("gemini:degraded", 90, "1")
    llm = mocker.Mock()
    llm.invoke.side_effect = _overloaded_503()
    mocker.patch.object(dispatch, "build_structured_llm", return_value=llm)

    with pytest.raises(type(_overloaded_503())):
        dispatch.generate_structured("p", IntentClassification, router=_every_backup_fails())

    llm.invoke.assert_called_once()


def test_a_gemini_success_leaves_no_degraded_flag(mocker):
    from app.core import cache

    _gemini(mocker, return_value=IntentClassification(intent="both"))
    router = _FakeStructuredRouter(replies={})

    assert dispatch.generate_structured("p", IntentClassification, router=router).intent == "both"
    assert router.calls == []
    assert cache.get_redis_client().get("gemini:degraded") is None


# --- _call_gemini(): reuses the existing, unmodified key pool -----------------------------


def test_call_gemini_goes_through_the_existing_key_pool_and_the_configured_client(mocker):
    fake_pool = mocker.Mock()
    fake_pool.call.side_effect = lambda fn: Served(fn("some-real-key"), "key-1")
    mocker.patch.object(dispatch, "get_key_pool", return_value=fake_pool)

    client = mocker.Mock()
    client.invoke.return_value.content = "hello from gemini"
    build_client = mocker.patch.object(dispatch, "build_gemini_chat_client", return_value=client)

    assert dispatch._call_gemini("some prompt") == "hello from gemini"
    build_client.assert_called_once_with("some-real-key")  # the key the pool handed it
    client.invoke.assert_called_once_with("some prompt")


def test_call_gemini_is_wrapped_by_the_shared_retry_policy():
    assert hasattr(dispatch._call_gemini, "retry")  # tenacity's own marker that gemini_retry wraps this
