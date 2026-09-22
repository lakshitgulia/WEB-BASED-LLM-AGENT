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

NOT yet wired into the live pipeline: app/graph/nodes.py still calls
Gemini directly through llm_client.py, bypassing this module entirely.
Swapping the pipeline over to this dispatch function is a separate, later
step, not done here.
"""

from app.core.retry import gemini_retry
from app.services.gemini_key_pool import get_key_pool
from app.services.llm_client import build_gemini_chat_client
from app.llm_gateway.router_config import build_router
from app.llm_gateway.tier_selector import select_tier


@gemini_retry
def _call_gemini(prompt: str) -> str:
    """One Gemini attempt through the existing, unmodified key pool — same
    retry policy (core/retry.py) and same per-key daily accounting
    (core/rate_limiter.py) as the live pipeline's structured-output path
    (app/services/llm_client.py), just unstructured (plain text out),
    since this dispatch layer is schema-agnostic.
    """
    return get_key_pool().call(lambda api_key: build_gemini_chat_client(api_key).invoke(prompt).content).value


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
        except Exception:
            pass  # every retry exhausted or the day's quota is spent — fall through to the cloud Router
    router = router or build_router()
    return router.completion(model="fast", messages=[{"role": "user", "content": prompt}], **completion_kwargs)
