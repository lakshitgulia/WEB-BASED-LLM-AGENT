"""One-off live confirmation for dispatch.generate_structured_router_only()
(Phase 9 Workstream C, DPR §20.6). This is a NEW code path — it skips
Gemini unconditionally, unlike generate_structured()'s Gemini-first
behavior already verified live for Phase 8 — so it has never actually been
exercised against a real provider before. Standing project rule: verify
anything provider-related fresh, don't trust an old/adjacent check.

Makes ONE real structured-output call through the actual Router (Groq ->
OpenRouter -> Hugging Face, whichever answers), reusing IntentClassification
(this workstream's own schema) with a trivial, unambiguous prompt.

Opt-in only (`pytest -m live`), like the rest of this project's live tests;
skips if none of the three Router-backing provider keys are configured.
"""

import pytest

from app.config import get_settings
from app.llm_gateway import dispatch
from app.schemas import IntentClassification

pytestmark = pytest.mark.live

_settings = get_settings()
_has_any_router_key = bool(_settings.GROQ_API_KEY or _settings.OPENROUTER_API_KEY or _settings.HUGGINGFACE_API_KEY)


@pytest.mark.skipif(not _has_any_router_key, reason="requires at least one real GROQ/OPENROUTER/HUGGINGFACE API key")
def test_generate_structured_router_only_gets_a_real_response_from_the_router():
    prompt = (
        "You are deciding how to best answer a user's question about an uploaded document. "
        "Document content:\nThe company's total revenue in fiscal year 2024 was $4.2 million.\n"
        "User's question:\nWhat was the company's total revenue in fiscal year 2024?\n"
        "This question is clearly answerable from the document content alone."
    )

    result = dispatch.generate_structured_router_only(prompt, IntentClassification)

    assert isinstance(result, IntentClassification)
    assert result.intent in ("doc_only", "web_only", "both", "ambiguous")
