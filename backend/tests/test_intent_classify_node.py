"""Tests for intent_classify_node (app/graph/nodes.py, DPR §20.6, Phase 9
Workstream C). Mocks dispatch.generate_structured_router_only — this
workstream's own new dispatch.py function — never a live call.
"""

import pytest

from app.graph.nodes import intent_classify_node
from app.schemas import IntentClassification

STATE = {
    "prompt": "Does this contract's termination clause match current law?",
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
    assert STATE["prompt"] in prompt
    assert STATE["extracted_content"] in prompt


def test_intent_classify_node_uses_state_prompt_not_standalone_query(mocker):
    """Documented judgment call (see the node's docstring): this
    workstream cannot assume ordering relative to query contextualization,
    so it reads state["prompt"] unconditionally, even if a
    standalone_query happens to also be present in state.
    """
    router_only = mocker.patch(
        "app.llm_gateway.dispatch.generate_structured_router_only",
        return_value=IntentClassification(intent="doc_only"),
    )
    state_with_both = dict(STATE, standalone_query="A totally different rewritten query")

    intent_classify_node(state_with_both)

    (prompt, _schema), _ = router_only.call_args
    assert STATE["prompt"] in prompt
    assert "A totally different rewritten query" not in prompt
