"""Tests for the intent classifier's prompt construction
(app/services/intent_classifier_service.py, DPR §20.6, Phase 9 Workstream
C). No LLM calls here — build_prompt is pure string rendering.
"""

from app.services import intent_classifier_service


def test_build_prompt_includes_the_query():
    prompt = intent_classifier_service.build_prompt(
        "What is the termination clause?", "Section 1: definitions. Section 2: termination."
    )
    assert "What is the termination clause?" in prompt


def test_build_prompt_includes_the_extracted_content():
    prompt = intent_classifier_service.build_prompt(
        "What is the termination clause?", "Section 1: definitions. Section 2: termination."
    )
    assert "Section 1: definitions. Section 2: termination." in prompt


def test_build_prompt_names_all_four_intent_categories():
    prompt = intent_classifier_service.build_prompt("q", "content")
    for category in ("doc_only", "web_only", "both", "ambiguous"):
        assert category in prompt


def test_build_prompt_actively_permits_honest_ambiguous_answers():
    """DPR §20.6/v11: the prompt must not bias the model away from
    ambiguous toward a guessed 'both'/'web_only'.
    """
    prompt = intent_classifier_service.build_prompt("q", "content")
    assert "genuinely" in prompt.lower() or "honest" in prompt.lower()
    assert "do not default" in prompt.lower() or "do not" in prompt.lower()


def test_build_prompt_handles_empty_extracted_content_without_erroring():
    prompt = intent_classifier_service.build_prompt("What year was this signed?", "")
    assert "What year was this signed?" in prompt
