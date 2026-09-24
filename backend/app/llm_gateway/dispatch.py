"""Phase 8 LLM gateway — Gemini-first dispatch (DPR §6, "option (c)",
decided 2026-09-22): the thin step that ties the existing, UNMODIFIED
Gemini path (app/services/gemini_key_pool.py + app/core/retry.py) together
with the litellm Router (router_config.py, Groq/OpenRouter/Hugging Face).

ARCHITECTURAL DEVIATION FROM DPR'S ORIGINAL SKETCH — recorded, not quietly
reworded away: DPR §6 originally showed Gemini as ordinary entries in one
Router model_list alongside the other 3 providers. As implemented, Gemini
is NOT a Router entry and never goes through litellm's own retry/cooldown/
rpm-tpm bookkeeping. It is tried FIRST, directly, through
gemini_key_pool.GeminiKeyPool's own retry/quota accounting — zero changes
made to core/retry.py, core/rate_limiter.py, or gemini_key_pool.py to get
here. Only when every configured Gemini key is genuinely exhausted for the
day (DailyQuotaExceeded), or Gemini fails some other way that survives
core.retry.gemini_retry's own retries, does this fall through to the
Router for Groq/OpenRouter/Hugging Face.

WHY: litellm's cooldown/rpm-tpm tracking has no concept of a PER-DAY quota
and is not Redis-backed by default, so routing Gemini through it would
silently desync it from the Redis counters GeminiKeyPool already keeps
correctly — the same failure mode this project hit once already this week
(the Gemini SDK's own hidden retry draining a key's budget uncounted).
Keeping Gemini out of the Router keeps that already-proven system entirely
untouched, at the cost of Gemini no longer being "just another Router
entry" the way DPR originally sketched it.

tier_selector.select_tier's "smart" outcome means "try Gemini first" at
THIS layer, not a literal Router tier — only "fast" (its Router meaning is
unchanged: Groq, cascading to "fallback" on its own if Groq is exhausted)
ever reaches the Router directly. A "smart" prompt that exhausts Gemini is
NOT stuck waiting on Gemini specifically — it falls through to the same
Router "fast" tier a "fast"-scored prompt would have used, so every prompt
still reaches a real provider.

Wired into the live pipeline (Phase 8, 2026-09-22): app/graph/nodes.py's
generate_node and query_contextualization_node call generate_structured()
below by default. The direct-Gemini path through llm_client.py is kept and
used only when a turn is explicitly marked gemini_only (the eval harness,
backend/eval/run_eval.py — see app/graph/state.py) so a scored run can
never silently mix in a non-Gemini answer.
"""

import json
import logging

from google.genai.errors import ServerError
from langsmith import traceable

from app.core import cache
from app.core.retry import gemini_retry
from app.services.gemini_key_pool import get_key_pool
from app.services.llm_client import build_gemini_chat_client, build_structured_llm, invoke_structured
from app.llm_gateway.router_config import build_router
from app.llm_gateway.tier_selector import select_tier

logger = logging.getLogger(__name__)

# After a Gemini 5xx ("high demand") that survives Gemini's own retry, every
# generate_structured call skips Gemini for this long and goes straight to the
# Router. Measured 2026-09-24 during a degraded window: 8 of 8 generation calls
# hit a 503 first and each spent 8.4-12.6s (attempt, 5s pause, attempt) before
# the Router answered in ~2-3s -- and Google charges every 503 to the daily
# quota. Kept in Redis so every worker process shares it.
GEMINI_DEGRADED_WINDOW_SECONDS = 90
_GEMINI_DEGRADED_KEY = "gemini:degraded"


def _gemini_is_degraded() -> bool:
    return cache.get_redis_client().get(_GEMINI_DEGRADED_KEY) is not None


def _mark_gemini_degraded() -> None:
    cache.get_redis_client().setex(_GEMINI_DEGRADED_KEY, GEMINI_DEGRADED_WINDOW_SECONDS, "1")


def _find_json_object(text: str) -> str | None:
    """The first brace-matched {...} block in `text`, not just the first
    '{' to the last '}' (a naive greedy regex over-captures when a model's
    reasoning preamble — some fallback models narrate one, unlike Gemini —
    itself contains stray braces).
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


@traceable(name="router_fallback_structured", run_type="chain")
def _call_router_structured(prompt: str, schema, router):
    """The fallback leg, as its own traced step — litellm's Router calls are
    not LangChain Runnables, so unlike the Gemini leg they get no LangSmith
    span automatically; this makes the fallthrough actually visible in a
    trace (DPR §6's "confirm LangSmith traces calls made through non-Gemini
    providers" open item), not just a silent success/failure inside
    generate_structured's own span.

    The fallback providers (Groq/OpenRouter/HF) have no reliable native
    structured-output mode through litellm for these models (verified
    2026-09-22: Groq rejects an auto-derived json_schema; OpenRouter's
    nemotron and HF's Llama both reject or ignore it) — instead the schema
    is embedded in a system prompt and the response is parsed as JSON. This
    is validated the same way real structured output is: schema.model_validate_json
    raises if it doesn't match, which is a real, visible failure, not a
    silent bad answer.

    Providers are tried one at a time, in model_list order (Groq ->
    OpenRouter -> Hugging Face), each at most once; ANY failure moves on to
    the next — an API error that survives litellm's own retries, or a 200
    whose content is empty or doesn't validate. The latter is not an
    exception litellm's own fallbacks can see, which is why the order is
    walked here: found live (2026-09-24), Groq returned empty content and
    the whole turn failed with the other two providers never tried.
    """
    schema_json = json.dumps(schema.model_json_schema())
    system_prompt = (
        "Reply with ONLY a single JSON object that validates against this JSON Schema, no other text: "
        + schema_json
        # Fallback models were observed (2026-09-22) getting nested-object
        # fields wrong without an explicit warning — e.g. returning
        # "citations": [1, 2, 3] (bare index numbers) instead of a list of
        # {"index": ..., "url": ..., "title": ...} objects as the schema
        # (via $defs/$ref) actually requires.
        + " Every field that the schema defines as an object or array of "
        "objects must be a real JSON object with all of ITS OWN required "
        "properties — never a bare string or number standing in for it."
    )
    models = [deployment["litellm_params"]["model"] for deployment in router.model_list]
    if not models:
        raise RuntimeError("No fallback provider configured: set GROQ_API_KEY, OPENROUTER_API_KEY or HUGGINGFACE_API_KEY.")
    last_error = None
    for model in models:
        try:
            response = router.completion(
                model=model,
                specific_deployment=True,
                # Generous: the real answer-generation prompt asks for a comprehensive,
                # multi-paragraph, multi-citation answer, and some fallback models
                # (Groq's openai/gpt-oss-20b) burn real completion-token budget on
                # hidden reasoning before any visible output. Observed live
                # (2026-09-22): 800 returned EMPTY content (cut off mid-reasoning);
                # 2048 returned a real ~350-word cited answer truncated mid-JSON
                # (cut off inside a string value, still invalid). 4096 leaves real
                # headroom for both the reasoning pass and a full JSON payload.
                max_tokens=4096,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
            )
            content = response.choices[0].message.content or ""
            block = _find_json_object(content) or content
            return schema.model_validate_json(block), response.model
        except Exception as exc:
            logger.warning("Fallback provider %s failed (%s); trying the next one, if any.", model, type(exc).__name__)
            last_error = exc
    raise last_error


@traceable(name="gateway_generate_structured", run_type="chain")
def generate_structured(prompt: str, schema, router=None):
    """Structured-output counterpart to generate(): Gemini first (identical
    code path to the pre-gateway pipeline — build_structured_llm +
    invoke_structured, unchanged, so a Gemini success behaves exactly as it
    always has), falling through to the Router on any failure that survives
    Gemini's own retries. @traceable so both attempts (and which one served
    the request) are visible in a trace, not just the outer LangGraph node.

    While Gemini is marked degraded (a 5xx within the last
    GEMINI_DEGRADED_WINDOW_SECONDS), the Router goes first; Gemini gets one
    last-resort attempt (a single call, no retry) only if every backup
    provider fails too, rather than failing a turn Gemini might still answer.
    """
    if _gemini_is_degraded():
        logger.info("Gemini returned a 5xx within the last %ss; skipping it, straight to the cloud Router.", GEMINI_DEGRADED_WINDOW_SECONDS)
        try:
            result, served_by = _call_router_structured(prompt, schema, router or build_router())
        except Exception as exc:
            logger.warning("Every backup provider failed (%s) while Gemini is marked degraded; trying Gemini once as a last resort.", type(exc).__name__)
            return build_structured_llm(schema).invoke(prompt)
        logger.info("Gateway fallback served by %s.", served_by)
        return result
    try:
        return invoke_structured(build_structured_llm(schema), prompt)
    except Exception as exc:
        if isinstance(exc, ServerError):
            _mark_gemini_degraded()
        logger.warning("Gemini generation unavailable (%s); falling through to the gateway's cloud Router.", type(exc).__name__)
    result, served_by = _call_router_structured(prompt, schema, router or build_router())
    logger.info("Gateway fallback served by %s.", served_by)
    return result


@traceable(name="gateway_generate_structured_router_only", run_type="chain")
def generate_structured_router_only(prompt: str, schema, router=None):
    """Structured-output entry point for callers that must NEVER attempt a
    Gemini call, under any circumstance — not even a first try. Unlike
    generate_structured() above, there is no tier check and no Gemini leg
    at all here: every call goes straight to the Router (Groq ->
    OpenRouter -> Hugging Face, via the existing _call_router_structured
    helper — identical schema-in-system-prompt technique Phase 8 already
    proved live for all three providers).

    First caller: Phase 9's intent classifier (DPR §20.6 — "Groq ->
    OpenRouter -> HF (Gemini deliberately skipped to conserve daily
    quota)"). The classifier runs on every prompt-present attachment turn,
    which is real added call volume against a Gemini daily quota that's
    already tight (§6) — DPR treats skipping Gemini here as a deliberate
    quota-conservation choice for a lower-stakes classification call, not
    an accident or an oversight.

    Purely additive: generate() and generate_structured() above are
    completely unchanged by this function's existence, and this reuses
    _call_router_structured rather than duplicating its logic.
    """
    result, served_by = _call_router_structured(prompt, schema, router or build_router())
    logger.info("Router-only structured call (Gemini skipped by design) served by %s.", served_by)
    return result


@gemini_retry
def _call_gemini(prompt: str) -> str:
    """One Gemini attempt through the existing, unmodified key pool — same
    retry policy (core/retry.py) and same per-key daily accounting
    (core/rate_limiter.py) as the live pipeline's structured-output path
    (app/services/llm_client.py), just unstructured (plain text out),
    since this dispatch layer is schema-agnostic.
    """
    return get_key_pool().call(lambda api_key: build_gemini_chat_client(api_key).invoke(prompt).content).value


@traceable(name="router_fallback_plain", run_type="chain")
def _call_router(prompt: str, router, **completion_kwargs):
    response = router.completion(model="fast", messages=[{"role": "user", "content": prompt}], **completion_kwargs)
    return response, response.model


@traceable(name="gateway_generate", run_type="chain")
def generate(prompt: str, router=None, **completion_kwargs):
    """Send `prompt` through the gateway. "smart" (select_tier) tries
    Gemini first; any failure that survives gemini_retry's own retries
    (including every key being exhausted for the day) falls through to the
    Router's "fast" tier. A "fast"-scored prompt skips Gemini and goes
    straight to the Router, whose own fallback cascade (fast -> fallback)
    still applies either way.
    """
    tier = select_tier(prompt)
    if tier == "smart":
        try:
            return _call_gemini(prompt)
        except Exception as exc:
            logger.warning("Gemini generation unavailable (%s); falling through to the gateway's cloud Router.", type(exc).__name__)
    response, served_by = _call_router(prompt, router or build_router(), **completion_kwargs)
    logger.info("Gateway fallback served by %s.", served_by)
    return response
