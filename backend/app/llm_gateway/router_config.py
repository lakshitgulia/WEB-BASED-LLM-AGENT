"""Phase 8 LLM gateway (DPR §6): builds the litellm `Router` and its
`model_list` from this project's own settings, instead of the DPR's
illustrative two-hardcoded-keys snippet — so it stays correct as Gemini
keys are added or removed from .env, exactly like
app/services/gemini_key_pool.py already does for the direct-Gemini path
this module does not yet replace.

Scope (Phase 8 kickoff): build the Router and prove each of the 4 cloud
providers is individually reachable through it (tests/test_llm_gateway_live.py).
This module is NOT yet wired into the graph (app/graph/nodes.py) —
generate_node and query_contextualization still call Gemini directly
through llm_client.py/gemini_key_pool.py, which own the app's real
daily-quota accounting. Swapping the pipeline over to route through this
Router is a separate, later step, not done here.

Known open item, carried over verbatim from DPR §6 ("Retry/rate-limiter
ownership"): core/rate_limiter.py's daily-quota tracking is Gemini-specific
and lives in Redis, outside litellm's own retry/cooldown/rpm-tpm
bookkeeping. Routing real Gemini traffic through this Router would bypass
that tracking entirely — until that's reconciled, this module's Gemini
entries are checked structurally only (no live call), never invoked for a
real request. See tests/test_llm_gateway_live.py for why.

Two model IDs were corrected from the DPR's original text during Phase 8
kickoff (2026-09-21/22 — see DPR §6 revision history for the check that
found each dead):
  - Groq: openai/gpt-oss-20b replaces groq/llama-3.3-70b-versatile, which
    returned model_not_found on this account (retired from Groq's catalog).
  - OpenRouter: nvidia/nemotron-3-super-120b-a12b:free replaces
    meta-llama/llama-3.3-70b-instruct:free, which had zero live serving
    endpoints. Re-verified genuinely free (price 0/0) and live with a real
    response immediately before this change.
"""

from litellm import Router

from app.config import get_settings
from app.llm_gateway.tier_selector import select_tier

# DPR §6 layer 1 (automatic): usage-based load balancing within a tier, and a
# fallback cascade smart -> fast -> fallback when a tier is exhausted.
_ROUTING_STRATEGY = "usage-based-routing-v2"
_FALLBACKS = [{"smart": ["fast", "fallback"]}, {"fast": ["fallback"]}]
_NUM_RETRIES = 2
_COOLDOWN_TIME = 30

GROQ_MODEL = "groq/openai/gpt-oss-20b"
OPENROUTER_MODEL = "openrouter/nvidia/nemotron-3-super-120b-a12b:free"
HUGGINGFACE_MODEL = "huggingface/meta-llama/Llama-3.1-8B-Instruct"


def build_model_list() -> list[dict]:
    """The Router's model_list, built only from providers that have a key
    configured — a provider with no key is simply left out, so the gateway
    degrades gracefully instead of failing to construct. Every configured
    Gemini key (settings.gemini_api_keys, not just two) gets its own
    "smart" entry, matching how gemini_key_pool.py already treats them.
    """
    settings = get_settings()
    model_list = []
    for key in settings.gemini_api_keys:
        model_list.append({
            "model_name": "smart",
            "litellm_params": {"model": "gemini/" + settings.GENERATION_MODEL, "api_key": key, "rpm": 15, "tpm": 1_000_000},
        })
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
    """
    return Router(
        model_list=build_model_list(),
        routing_strategy=_ROUTING_STRATEGY,
        fallbacks=_FALLBACKS,
        num_retries=_NUM_RETRIES,
        cooldown_time=_COOLDOWN_TIME,
    )


def generate(prompt: str, router: Router | None = None, **completion_kwargs):
    """Send `prompt` through the gateway: pick a starting tier via
    tier_selector.select_tier (DPR §6 layers 2/3), then let the given (or a
    freshly built) Router's own fallback cascade (layer 1) take it from
    there. This is what actually connects the three routing layers into one
    gateway, rather than leaving tier_selector.py and this module as two
    unconnected pieces. NOT yet called from app/graph/nodes.py — see this
    module's docstring for why swapping the live pipeline over to it is a
    separate, later step.
    """
    router = router or build_router()
    tier = select_tier(prompt)
    return router.completion(model=tier, messages=[{"role": "user", "content": prompt}], **completion_kwargs)
