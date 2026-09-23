"""ColPali visual-retrieval fallback (DPR §20.4/§20.5, Phase 9 Workstream B).

ColPali runs as a standalone host-side process on Apple Silicon only,
outside Docker (DPR §20.4, v12 architecture decision) — this module is
the HTTP client wrapper the Dockerized backend calls into it with. See
colpali_host/README.md for that process's own setup/run instructions and
API shape.

This module owns two things the host-side process deliberately does not
(DPR §20.5): calling the vision-capable OpenRouter model to turn the
retrieved page image(s) into text, and the API key that requires. The
host-side process is retrieval-only and never sees an OpenRouter key.
"""

import logging
import platform
from typing import Literal

import httpx
import litellm

from app.config import get_settings

logger = logging.getLogger(__name__)

# The free OpenRouter vision model to use for describing ColPali-retrieved
# page images (DPR §20.5). Live-verified this session (real
# litellm.completion() calls with real base64-encoded PNGs, correctly
# describing solid red/blue test images; confirmed genuinely free via
# OpenRouter's live /api/v1/models endpoint — pricing.prompt == "0" and
# pricing.completion == "0"). Per this project's "no silent provider
# substitution" rule: if this exact model string stops working, that is
# reported back, never silently swapped for another model.
VISION_MODEL = "openrouter/nex-agi/nex-n2.5-mini:free"

# Short timeout for the reachability check against the host-side process's
# /health route (DPR's own wording: "a lightweight health-check route so
# the client side can do a fast reachability check rather than sending a
# full document just to find out the service is down"). Deliberately much
# shorter than the /retrieve timeout below — a hung/unreachable service
# should fail fast, not make a document-upload turn hang.
_HEALTH_CHECK_TIMEOUT_SECONDS = 2.0

# Generous timeout for the actual /retrieve call — real page rasterization
# plus, when a document has more pages than the host service's own cap,
# real ColPali/ColQwen MPS inference to select among them.
_RETRIEVE_TIMEOUT_SECONDS = 60.0

_VISION_PROMPT = (
    "Describe this scanned document page in detail: transcribe or summarize "
    "all readable text, and describe any tables, charts, diagrams, or "
    "figures precisely enough that someone who cannot see the image could "
    "answer questions about its content."
)


class ColPaliUnavailable(Exception):
    """Raised when this environment cannot serve a ColPali fallback right
    now. `reason` distinguishes two genuinely different situations that
    need two different user-facing messages (DPR §20.4/§18):

    - "non_mac": a structural hardware limitation — this host can never
      run ColPali, no setup step fixes it.
    - "service_not_running": a Mac host, but the standalone host-side
      ColPali process isn't currently reachable — fixable by starting it.
    """

    def __init__(self, reason: Literal["non_mac", "service_not_running"], message: str):
        super().__init__(message)
        self.reason = reason
        self.message = message


def _is_apple_silicon_mac() -> bool:
    """The host THIS process is running on. Note this is the backend
    process's own platform — when the backend runs Dockerized (its normal
    deployment shape, DPR §14), that is the Linux container's platform,
    not necessarily the underlying physical machine's; this deliberately
    matches DPR §20.4's instruction to check the host's own platform with
    no network round trip, mirroring how developer-machine-only fallbacks
    are detected elsewhere in this project (DPR §6, Ollama).
    """
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _non_mac_error() -> ColPaliUnavailable:
    return ColPaliUnavailable(
        reason="non_mac",
        message=(
            "Full support for scanned/image-based documents requires a "
            "Mac-only feature not available in this environment; "
            "extraction was attempted but may be incomplete."
        ),
    )


def _service_not_running_error() -> ColPaliUnavailable:
    return ColPaliUnavailable(
        reason="service_not_running",
        message="Full scanned-document support needs the local ColPali service — please start it and try again.",
    )


def _check_service_reachable(base_url: str) -> None:
    """Fast reachability check against the host-side process's /health
    route — no document bytes sent, per DPR's "fast reachability check
    rather than sending a full document just to find out the service is
    down." Raises ColPaliUnavailable(reason="service_not_running") on any
    connection failure or non-2xx response.
    """
    try:
        response = httpx.get(f"{base_url}/health", timeout=_HEALTH_CHECK_TIMEOUT_SECONDS)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.info("ColPali host-side service unreachable at %s: %s", base_url, exc)
        raise _service_not_running_error() from exc


def _retrieve_page_images(base_url: str, file_bytes: bytes, filename: str) -> list[dict]:
    """Calls the host-side process's /retrieve endpoint. Returns the
    "pages" list from its response (see colpali_host/main.py's docstring
    for the exact shape: [{"page_number": int, "image_base64": str}, ...]).
    Any failure here (connection error, timeout, non-2xx, malformed
    response) is translated to ColPaliUnavailable(reason="service_not_running")
    — from the caller's perspective this is the same fixable situation as
    the service not being reachable at all: something about the host-side
    process isn't working right now.
    """
    try:
        response = httpx.post(
            f"{base_url}/retrieve",
            files={"file": (filename, file_bytes)},
            timeout=_RETRIEVE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        pages = response.json()["pages"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        logger.warning("ColPali host-side /retrieve call failed: %s", exc)
        raise _service_not_running_error() from exc

    if not pages:
        raise _service_not_running_error()
    return pages


def _describe_pages_with_vision_model(pages: list[dict]) -> str:
    """One litellm.completion() call to VISION_MODEL per retrieved page
    image (DPR §20.5: "a vision-capable OpenRouter model reads them and
    produces a text description"), concatenated into one description. Uses
    the same litellm.completion(model="openrouter/...", api_key=...,
    messages=[...]) convention as app/llm_gateway/dispatch.py /
    router_config.py (OpenRouter entries) — this call bypasses the Router
    entirely since it targets one specific free vision model directly, not
    the text-generation tier system.
    """
    settings = get_settings()
    descriptions = []
    for page in pages:
        image_url = f"data:image/png;base64,{page['image_base64']}"
        response = litellm.completion(
            model=VISION_MODEL,
            api_key=settings.OPENROUTER_API_KEY,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _VISION_PROMPT},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
        )
        text = response.choices[0].message.content
        descriptions.append(f"[Page {page['page_number']}]\n{text}")
    return "\n\n".join(descriptions)


def describe_scanned_document(file_bytes: bytes, filename: str) -> str:
    """Retrieve the relevant page image(s) from `file_bytes` via the
    host-side ColPali process, then describe them with the free OpenRouter
    vision model (DPR §20.5). Returns the vision model's text description,
    to be treated exactly like Docling-extracted text by every downstream
    consumer (`extraction_method="colpali_vision"`).

    Raises ColPaliUnavailable when this environment cannot serve the
    fallback right now (see the exception's `reason` values above) —
    callers must catch this and degrade per DPR §20.4, not let it
    propagate as a generic 500.
    """
    if not _is_apple_silicon_mac():
        # No network call attempted — DPR §20.4's explicit requirement:
        # a structural hardware limitation is decided instantly, never a
        # wasted round trip to a service that could never have helped.
        raise _non_mac_error()

    base_url = get_settings().COLPALI_SERVICE_URL
    _check_service_reachable(base_url)
    pages = _retrieve_page_images(base_url, file_bytes, filename)
    try:
        return _describe_pages_with_vision_model(pages)
    except ColPaliUnavailable:
        raise
    except Exception as exc:
        # The vision-model call is the one remaining way this function
        # could otherwise raise something a caller sees as a generic 500
        # (e.g. an OpenRouter outage, an auth failure). Per this module's
        # contract, translate it into the same fixable-sounding bucket as
        # the host-side process being unreachable — from the caller's
        # perspective, "the fallback pipeline isn't working right now" is
        # true either way, and the two ColPaliUnavailable reasons this
        # interface defines don't have a third bucket for it. This is
        # NOT the "no silent provider substitution" case (this module's
        # docstring/VISION_MODEL comment): the model string itself is
        # never swapped for another one here, only the failure is
        # translated into this module's existing error contract.
        logger.exception("ColPali vision-description call failed unexpectedly")
        raise _service_not_running_error() from exc
