"""Tests for intent_classify_node (app/graph/nodes.py, DPR §20.6, Phase 9
Workstream C — updated by the Phase 9 central integration, which resolved
the state["prompt"] vs. standalone_query ordering question: this node now
reads state["standalone_query"], since the central pipeline.py wiring
always runs query_contextualization_node before intent_classify_node on
an attachment turn with a query. Mocks
dispatch.generate_structured_router_only — never a live call.
"""

import pytest

from app.graph.nodes import intent_classify_node
from app.schemas import IntentClassification

STATE = {
    "prompt": "Does this contract's termination clause match current law?",
    "standalone_query": "Does this contract's termination clause match current law?",
    "extracted_content": "Section 7: Either party may terminate with 30 days notice.",
}


@pytest.mark.parametrize("intent", ["doc_only", "web_only", "both", "ambiguous"])
def test_intent_classify_node_round_trips_every_possible_intent(mocker, intent):
    mocker.patch(
        "app.llm_gateway.dispatch.generate_structured_router_only",
        return_value=IntentClassification(intent=intent),
    )

    result = intent_classify_node(STATE)

    assert result == {"intent": intent}


def test_intent_classify_node_calls_the_router_only_dispatch_function_not_the_gemini_first_one(mocker):
    router_only = mocker.patch(
        "app.llm_gateway.dispatch.generate_structured_router_only",
        return_value=IntentClassification(intent="doc_only"),
    )
    gemini_first = mocker.patch("app.llm_gateway.dispatch.generate_structured")

    intent_classify_node(STATE)

    router_only.assert_called_once()
    gemini_first.assert_not_called()


def test_intent_classify_node_calls_with_a_prompt_containing_both_query_and_extracted_content(mocker):
    router_only = mocker.patch(
        "app.llm_gateway.dispatch.generate_structured_router_only",
        return_value=IntentClassification(intent="both"),
    )

    intent_classify_node(STATE)

    assert router_only.call_count == 1
    (prompt, schema), _ = router_only.call_args
    assert schema is IntentClassification
    assert STATE["standalone_query"] in prompt
    assert STATE["extracted_content"] in prompt


def test_intent_classify_node_uses_standalone_query_not_the_raw_prompt(mocker):
    """Phase 9 central integration's resolution of the ordering question
    (see the node's docstring): pipeline.py always runs
    query_contextualization_node before this node on an attachment turn
    with a query, so this node reads the fully-resolved standalone_query
    — not the raw, possibly-pronoun-laden original prompt — regardless of
    whether the two happen to differ (e.g. a follow-up question on a
    multi-turn attachment conversation).
    """
    router_only = mocker.patch(
        "app.llm_gateway.dispatch.generate_structured_router_only",
        return_value=IntentClassification(intent="doc_only"),
    )
    state_with_different_values = dict(STATE, prompt="does it?", standalone_query="Does this contract's termination clause match current law?")

    intent_classify_node(state_with_different_values)

    (prompt, _schema), _ = router_only.call_args
    assert state_with_different_values["standalone_query"] in prompt
    assert "does it?" not in prompt
