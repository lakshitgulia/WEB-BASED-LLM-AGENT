"""Phase 8 LLM gateway (DPR §6): builds the litellm `Router` and its
`model_list` for the 3 NON-GEMINI cloud providers, from this project's own
settings rather than the DPR's illustrative hardcoded-keys snippet.

Architectural decision (2026-09-22, DPR §6 "option (c)"): Gemini is
deliberately NOT a Router model_list entry and never goes through
litellm's own retry/cooldown/rpm-tpm bookkeeping — see
app/llm_gateway/dispatch.py, which tries Gemini first through the
existing, UNMODIFIED GeminiKeyPool/core.retry path, and only falls
through to this Router (for Groq/OpenRouter/Hugging Face) when every
Gemini key is genuinely exhausted for the day or Gemini fails some other
non-retryable way. Reasoning is in dispatch.py's module docstring and DPR
§6. This is a deviation from the DPR's original single-Router sketch
(which showed Gemini as ordinary model_list entries) — recorded, not
silently reworded away.

Scope (Phase 8): build the Router and prove each of the 3 providers it
owns is individually reachable through it (tests/test_llm_gateway_live.py
for raw reachability; app/llm_gateway/dispatch.py's own live verification
for the actual wired structured-output path). Wired into the graph
(app/graph/nodes.py) as of Phase 8's wiring step — see dispatch.py's
module docstring.

Three model IDs were corrected from the DPR's original text, each found
dead or non-compliant by a real live call (see DPR §6 revision history):
  - Groq: openai/gpt-oss-20b replaces groq/llama-3.3-70b-versatile, which
    returned model_not_found on this account (retired from Groq's catalog).
  - OpenRouter: nvidia/nemotron-3-super-120b-a12b:free replaces
    meta-llama/llama-3.3-70b-instruct:free, which had zero live serving
    endpoints. Re-verified genuinely free (price 0/0) and live with a real
    response immediately before this change.
  - Hugging Face: Qwen/Qwen2.5-72B-Instruct replaces
    meta-llama/Llama-3.1-8B-Instruct (2026-09-22) — the Llama model was
    reachable but, verified live through the actual wired dispatch path
    (not just a raw "reply with pong" reachability check), consistently
    echoed the JSON Schema itself back instead of filling it in, even
    after a strengthened anti-echo instruction. Qwen2.5-72B-Instruct
    passed the same live structured-output check (both StandaloneQuery
    and the nested-object AnswerWithCitations schema) on the first
    attempt, with the identical schema-in-prompt technique, no prompt
    tricks. Confirmed genuinely free: this account is not HF Pro
    (`isPro: false` on `/api/whoami-v2`) and the call succeeded with no
    payment-required error, via HF's standard free Inference Providers
    routing (novita/deepinfra), the same mechanism the prior model used.
"""

from litellm import Router

from app.config import get_settings

# DPR §6 layer 1 (automatic): usage-based load balancing within the "fast"
# tier if it ever has multiple entries, and a fallback cascade fast ->
# fallback when "fast" is exhausted. No "smart" tier here — see this
# module's docstring: Gemini is a preceding dispatch step, not a Router entry.
_ROUTING_STRATEGY = "usage-based-routing-v2"
_FALLBACKS = [{"fast": ["fallback"]}]
_NUM_RETRIES = 2
_COOLDOWN_TIME = 30

GROQ_MODEL = "groq/openai/gpt-oss-20b"
OPENROUTER_MODEL = "openrouter/nvidia/nemotron-3-super-120b-a12b:free"
HUGGINGFACE_MODEL = "huggingface/Qwen/Qwen2.5-72B-Instruct"


def build_model_list() -> list[dict]:
    """The Router's model_list for Groq/OpenRouter/Hugging Face — Gemini is
    deliberately excluded (see module docstring). Built only from providers
    that have a key configured; a provider with no key is simply left out,
    so the gateway degrades gracefully instead of failing to construct.
    """
    settings = get_settings()
    model_list = []
    if settings.GROQ_API_KEY:
        model_list.append({
            "model_name": "fast",
            "litellm_params": {"model": GROQ_MODEL, "api_key": settings.GROQ_API_KEY, "rpm": 30, "tpm": 10_000},
        })
    if settings.OPENROUTER_API_KEY:
        model_list.append({
            "model_name": "fallback",
            "litellm_params": {"model": OPENROUTER_MODEL, "api_key": settings.OPENROUTER_API_KEY, "rpm": 20},
        })
    if settings.HUGGINGFACE_API_KEY:
        model_list.append({
            "model_name": "fallback",
            "litellm_params": {"model": HUGGINGFACE_MODEL, "api_key": settings.HUGGINGFACE_API_KEY},
        })
    return model_list


def build_router() -> Router:
    """A fresh Router over the currently-configured providers. Not cached:
    like get_key_pool(), rebuilding from settings each time means a changed
    .env is picked up without restarting anything mid-process.

    Orchestrating this alongside Gemini (deciding when to use it at all) is
    app/llm_gateway/dispatch.py's job, not this module's — see its
    docstring and this module's for why.
    """
    return Router(
        model_list=build_model_list(),
        routing_strategy=_ROUTING_STRATEGY,
        fallbacks=_FALLBACKS,
        num_retries=_NUM_RETRIES,
        cooldown_time=_COOLDOWN_TIME,
    )
