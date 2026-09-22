"""Tests for the ColPali visual-retrieval fallback's HTTP client wrapper
(app/services/colpali_service.py, DPR §20.4/§20.5, Phase 9 Workstream B).

No live calls, no host-side ColPali process required, no OpenRouter key
required: platform detection, the host-side process's HTTP endpoints, and
litellm.completion() are all mocked at their respective boundaries.

Three branches, matching DPR §18's dedicated risk entry for this exact
distinction:
  1. non-Mac host -> ColPaliUnavailable(reason="non_mac"), decided with NO
     network call at all.
  2. Mac host, host-side process unreachable -> ColPaliUnavailable(reason=
     "service_not_running").
  3. Mac host, host-side process reachable -> real (mocked) retrieval +
     vision-description round trip, returns the description text.
"""

import httpx
import pytest

from app.config import Settings
from app.services import colpali_service
from app.services.colpali_service import ColPaliUnavailable, describe_scanned_document


def _settings(**overrides):
    overrides.setdefault("COLPALI_SERVICE_URL", "http://fake-colpali-host:8077")
    overrides.setdefault("OPENROUTER_API_KEY", "fake-openrouter-key")
    return Settings(_env_file=None, **overrides)


def _patch_settings(mocker, **overrides):
    mocker.patch.object(colpali_service, "get_settings", return_value=_settings(**overrides))


def _patch_platform(mocker, *, is_mac: bool):
    mocker.patch.object(colpali_service, "_is_apple_silicon_mac", return_value=is_mac)


class _FakeVisionResponse:
    """Minimal stand-in for a litellm ModelResponse from a vision-capable
    chat completion -- colpali_service.py only reads
    .choices[0].message.content.
    """

    def __init__(self, text: str):
        self.choices = [_FakeChoice(text)]


class _FakeChoice:
    def __init__(self, text: str):
        self.message = _FakeMessage(text)


class _FakeMessage:
    def __init__(self, text: str):
        self.content = text


class _FakeHTTPResponse:
    """Minimal stand-in for an httpx.Response: .raise_for_status() is a
    no-op on success, .json() returns the given payload.
    """

    def __init__(self, json_payload=None):
        self._json_payload = json_payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._json_payload


# --- _is_apple_silicon_mac() itself, unmocked -- mutation-sensitive -------------
#
# Every other test in this file mocks _is_apple_silicon_mac() wholesale, so
# none of them would notice if its own "Darwin AND arm64" logic broke (e.g.
# a mutation to "Darwin OR arm64"). These four exercise the real function,
# mocking only platform.system()/platform.machine() underneath it, so that
# exact mutation is caught: an Intel Mac (Darwin, x86_64) must NOT qualify
# -- MPS requires Apple Silicon specifically, not just macOS.


def test_is_apple_silicon_mac_true_for_darwin_arm64(mocker):
    mocker.patch.object(colpali_service.platform, "system", return_value="Darwin")
    mocker.patch.object(colpali_service.platform, "machine", return_value="arm64")

    assert colpali_service._is_apple_silicon_mac() is True


def test_is_apple_silicon_mac_false_for_intel_mac(mocker):
    """The mutation this exists to catch: "and" weakened to "or" would make
    this return True, incorrectly treating an Intel Mac as ColPali-capable.
    """
    mocker.patch.object(colpali_service.platform, "system", return_value="Darwin")
    mocker.patch.object(colpali_service.platform, "machine", return_value="x86_64")

    assert colpali_service._is_apple_silicon_mac() is False


def test_is_apple_silicon_mac_false_for_linux_arm64(mocker):
    """The other half of the same mutation: "or" would also make this
    return True for an arm64 Linux box, which can never have MPS.
    """
    mocker.patch.object(colpali_service.platform, "system", return_value="Linux")
    mocker.patch.object(colpali_service.platform, "machine", return_value="aarch64")

    assert colpali_service._is_apple_silicon_mac() is False


def test_is_apple_silicon_mac_false_for_windows(mocker):
    mocker.patch.object(colpali_service.platform, "system", return_value="Windows")
    mocker.patch.object(colpali_service.platform, "machine", return_value="AMD64")

    assert colpali_service._is_apple_silicon_mac() is False


# --- Branch 1: non-Mac host -----------------------------------------------------


def test_non_mac_host_raises_immediately_with_no_network_call_attempted(mocker):
    _patch_platform(mocker, is_mac=False)
    get_mock = mocker.patch.object(colpali_service.httpx, "get")
    post_mock = mocker.patch.object(colpali_service.httpx, "post")
    completion_mock = mocker.patch.object(colpali_service.litellm, "completion")

    with pytest.raises(ColPaliUnavailable) as exc_info:
        describe_scanned_document(b"some file bytes", "scanned.pdf")

    assert exc_info.value.reason == "non_mac"
    # The whole point of the platform check: no reachability check, no
    # retrieval call, no vision call -- a structural hardware limitation is
    # decided instantly, never behind a wasted round trip.
    get_mock.assert_not_called()
    post_mock.assert_not_called()
    completion_mock.assert_not_called()


def test_non_mac_error_message_explains_the_mac_only_limitation_not_a_generic_failure(mocker):
    _patch_platform(mocker, is_mac=False)

    with pytest.raises(ColPaliUnavailable) as exc_info:
        describe_scanned_document(b"some file bytes", "scanned.pdf")

    message = exc_info.value.message
    assert "Mac" in message
    assert "not available in this environment" in message


# --- Branch 2: Mac host, service not running -------------------------------------


def test_mac_host_with_unreachable_service_raises_service_not_running(mocker):
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", side_effect=httpx.ConnectError("Connection refused"))
    post_mock = mocker.patch.object(colpali_service.httpx, "post")

    with pytest.raises(ColPaliUnavailable) as exc_info:
        describe_scanned_document(b"some file bytes", "scanned.pdf")

    assert exc_info.value.reason == "service_not_running"
    # A dead health check means /retrieve is never attempted either.
    post_mock.assert_not_called()


def test_mac_host_with_health_check_timeout_also_raises_service_not_running(mocker):
    """Not just connection-refused -- any way the reachability check fails
    (timeout included) must land in the same fixable "start the service"
    bucket, not surface as an unrelated error.
    """
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", side_effect=httpx.TimeoutException("timed out"))

    with pytest.raises(ColPaliUnavailable) as exc_info:
        describe_scanned_document(b"some file bytes", "scanned.pdf")

    assert exc_info.value.reason == "service_not_running"


def test_service_not_running_message_tells_the_user_to_start_the_service(mocker):
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", side_effect=httpx.ConnectError("Connection refused"))

    with pytest.raises(ColPaliUnavailable) as exc_info:
        describe_scanned_document(b"some file bytes", "scanned.pdf")

    message = exc_info.value.message
    assert "local ColPali service" in message
    assert "start" in message.lower()


def test_the_two_colpaliunavailable_messages_are_genuinely_different_strings(mocker):
    """Not just "both truthy" -- the two reasons need genuinely distinct
    wording (DPR §20.4/§18) since a caller surfaces `message` verbatim to
    the user, and the two situations call for different user reactions
    (nothing to do vs. go start a service).
    """
    _patch_platform(mocker, is_mac=False)
    with pytest.raises(ColPaliUnavailable) as non_mac_exc:
        describe_scanned_document(b"bytes", "scanned.pdf")

    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", side_effect=httpx.ConnectError("Connection refused"))
    with pytest.raises(ColPaliUnavailable) as not_running_exc:
        describe_scanned_document(b"bytes", "scanned.pdf")

    assert non_mac_exc.value.message != not_running_exc.value.message
    assert non_mac_exc.value.reason != not_running_exc.value.reason


def test_retrieve_call_failure_after_a_healthy_check_also_degrades_to_service_not_running(mocker):
    """A race (service answers /health but then dies, or /retrieve itself
    errors) is still the same "host-side process isn't working right now"
    situation from the caller's perspective -- not a generic unhandled
    exception.
    """
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", return_value=_FakeHTTPResponse())
    mocker.patch.object(colpali_service.httpx, "post", side_effect=httpx.ReadTimeout("timed out"))

    with pytest.raises(ColPaliUnavailable) as exc_info:
        describe_scanned_document(b"some file bytes", "scanned.pdf")

    assert exc_info.value.reason == "service_not_running"


def test_retrieve_response_with_no_pages_also_degrades_to_service_not_running(mocker):
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", return_value=_FakeHTTPResponse())
    mocker.patch.object(colpali_service.httpx, "post", return_value=_FakeHTTPResponse(json_payload={"pages": []}))

    with pytest.raises(ColPaliUnavailable) as exc_info:
        describe_scanned_document(b"some file bytes", "scanned.pdf")

    assert exc_info.value.reason == "service_not_running"


def test_vision_model_failure_after_successful_retrieval_also_degrades_to_service_not_running_not_a_generic_500(mocker):
    """The retrieval half succeeding doesn't matter if the vision call then
    blows up (e.g. an OpenRouter outage) -- the contract is that NOTHING
    but ColPaliUnavailable ever escapes this function.
    """
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", return_value=_FakeHTTPResponse())
    mocker.patch.object(
        colpali_service.httpx,
        "post",
        return_value=_FakeHTTPResponse(json_payload={"pages": [{"page_number": 1, "image_base64": "eA=="}]}),
    )
    mocker.patch.object(colpali_service.litellm, "completion", side_effect=RuntimeError("OpenRouter is down"))

    with pytest.raises(ColPaliUnavailable) as exc_info:
        describe_scanned_document(b"bytes", "scanned.pdf")

    assert exc_info.value.reason == "service_not_running"


# --- Branch 3: Mac host, service running (happy path) ----------------------------


def test_mac_host_with_running_service_returns_the_vision_models_description(mocker):
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", return_value=_FakeHTTPResponse())
    mocker.patch.object(
        colpali_service.httpx,
        "post",
        return_value=_FakeHTTPResponse(json_payload={"pages": [{"page_number": 1, "image_base64": "ZmFrZXBuZw=="}]}),
    )
    mocker.patch.object(colpali_service.litellm, "completion", return_value=_FakeVisionResponse("A chart showing quarterly revenue."))

    result = describe_scanned_document(b"some file bytes", "scanned.pdf")

    assert "A chart showing quarterly revenue." in result


def test_happy_path_sends_the_correct_request_shapes_to_the_host_service_and_the_vision_model(mocker):
    """Not just "a value comes back" -- the exact request shapes downstream
    services depend on: the host-side /retrieve call carries the real
    filename and file bytes, and the vision-model call uses the exact
    live-verified free model string with the retrieved image data actually
    reaching it.
    """
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker, OPENROUTER_API_KEY="the-real-openrouter-key")
    mocker.patch.object(colpali_service.httpx, "get", return_value=_FakeHTTPResponse())
    post_mock = mocker.patch.object(
        colpali_service.httpx,
        "post",
        return_value=_FakeHTTPResponse(json_payload={"pages": [{"page_number": 1, "image_base64": "ZmFrZXBuZw=="}]}),
    )
    completion_mock = mocker.patch.object(
        colpali_service.litellm, "completion", return_value=_FakeVisionResponse("A red rectangle.")
    )

    describe_scanned_document(b"raw pdf bytes here", "invoice.pdf")

    # The host-side /retrieve call: real filename, real file bytes, hitting
    # this environment's configured COLPALI_SERVICE_URL.
    post_args, post_kwargs = post_mock.call_args
    assert post_args[0] == "http://fake-colpali-host:8077/retrieve"
    assert post_kwargs["files"]["file"] == ("invoice.pdf", b"raw pdf bytes here")

    # The vision-model call: the exact live-verified free OpenRouter model
    # string, this environment's OpenRouter key, and the retrieved page
    # image's base64 data actually present in the message content sent
    # to litellm.completion().
    completion_args, completion_kwargs = completion_mock.call_args
    assert completion_kwargs["model"] == "openrouter/nex-agi/nex-n2.5-mini:free"
    assert completion_kwargs["api_key"] == "the-real-openrouter-key"
    content = completion_kwargs["messages"][0]["content"]
    image_items = [item for item in content if item["type"] == "image_url"]
    assert len(image_items) == 1
    assert "ZmFrZXBuZw==" in image_items[0]["image_url"]["url"]


def test_happy_path_describes_every_retrieved_page_not_just_the_first(mocker):
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    mocker.patch.object(colpali_service.httpx, "get", return_value=_FakeHTTPResponse())
    mocker.patch.object(
        colpali_service.httpx,
        "post",
        return_value=_FakeHTTPResponse(
            json_payload={
                "pages": [
                    {"page_number": 2, "image_base64": "cGFnZTI="},
                    {"page_number": 5, "image_base64": "cGFnZTU="},
                ]
            }
        ),
    )
    completion_mock = mocker.patch.object(
        colpali_service.litellm,
        "completion",
        side_effect=[_FakeVisionResponse("Description of page 2."), _FakeVisionResponse("Description of page 5.")],
    )

    result = describe_scanned_document(b"some file bytes", "scanned.pdf")

    assert completion_mock.call_count == 2
    assert "Description of page 2." in result
    assert "Description of page 5." in result


def test_reachability_check_happens_before_retrieval_is_ever_attempted(mocker):
    """Ordering matters: the cheap /health check must run before the more
    expensive /retrieve call, not after -- otherwise the "fast reachability
    check" DPR asks for wouldn't actually save anything.
    """
    _patch_platform(mocker, is_mac=True)
    _patch_settings(mocker)
    call_order = []
    mocker.patch.object(
        colpali_service.httpx,
        "get",
        side_effect=lambda *a, **k: (call_order.append("health"), _FakeHTTPResponse())[1],
    )
    mocker.patch.object(
        colpali_service.httpx,
        "post",
        side_effect=lambda *a, **k: (
            call_order.append("retrieve"),
            _FakeHTTPResponse(json_payload={"pages": [{"page_number": 1, "image_base64": "eA=="}]}),
        )[1],
    )
    mocker.patch.object(colpali_service.litellm, "completion", return_value=_FakeVisionResponse("ok"))

    describe_scanned_document(b"bytes", "scanned.pdf")

    assert call_order == ["health", "retrieve"]
