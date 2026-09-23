"""Tests for the Gemini-first dispatch layer (app/llm_gateway/dispatch.py,
DPR §6 "option (c)", decided 2026-09-22). No live calls, no key required.
"""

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


class _FakeStructuredRouter:
    def __init__(self, content: str):
        self._content = content
        self.calls = []

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeStructuredResponse(self._content)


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
    assert router.calls[0]["model"] == "fast"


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
