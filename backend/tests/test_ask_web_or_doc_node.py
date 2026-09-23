"""Tests for ask_web_or_doc_node (app/graph/nodes.py, DPR §20.6/v11, Phase 9
Workstream D) and the real LangGraph interrupt()/Command(resume=...)
mechanism it relies on.

Calling ask_web_or_doc_node(state) directly (the way intent_classify_node's
own tests call that node) is NOT possible here — interrupt() calls
langgraph.config.get_config() internally, which raises RuntimeError outside
a running graph (live-verified). So "isolation" for an interrupt()-based
node means a minimal StateGraph wired around just this one node — not the
full production graph, but nothing about the interrupt/resume mechanism
itself is mocked. Only a real InMemorySaver + real graph.ainvoke()/
Command(resume=...) round trip proves the mechanism actually works, per the
workstream brief.
"""

import uuid

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from typing_extensions import TypedDict

from app.graph.nodes import ask_web_or_doc_node
from app.schemas import AMBIGUOUS_INTENT_CHOICES, AMBIGUOUS_INTENT_QUESTION


class _State(TypedDict, total=False):
    intent: str


def _build_test_graph():
    """A tiny graph exercising just ask_web_or_doc_node — not the full
    production graph (that wiring is central pipeline.py integration,
    landing later, out of this workstream's scope).
    """
    builder = StateGraph(_State)
    builder.add_node("ask", ask_web_or_doc_node)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    return builder.compile(checkpointer=InMemorySaver())


def _fresh_config():
    return {"configurable": {"thread_id": uuid.uuid4().hex}}


@pytest.mark.asyncio
async def test_first_invoke_pauses_with_the_expected_question_and_options():
    graph = _build_test_graph()
    config = _fresh_config()

    result = await graph.ainvoke({"intent": "ambiguous"}, config=config)

    assert "__interrupt__" in result
    interrupt_value = result["__interrupt__"][0].value
    assert interrupt_value["question"] == AMBIGUOUS_INTENT_QUESTION
    assert interrupt_value["options"] == list(AMBIGUOUS_INTENT_CHOICES)


@pytest.mark.asyncio
async def test_no_both_option_and_no_open_ended_third_option_is_ever_offered():
    graph = _build_test_graph()
    config = _fresh_config()

    result = await graph.ainvoke({"intent": "ambiguous"}, config=config)

    options = result["__interrupt__"][0].value["options"]
    assert options == ["web_search", "document_only"]
    assert "both" not in options
    assert len(options) == 2


@pytest.mark.asyncio
async def test_resuming_with_web_search_produces_intent_web_only():
    graph = _build_test_graph()
    config = _fresh_config()

    await graph.ainvoke({"intent": "ambiguous"}, config=config)
    result = await graph.ainvoke(Command(resume="web_search"), config=config)

    assert "__interrupt__" not in result
    assert result == {"intent": "web_only"}


@pytest.mark.asyncio
async def test_resuming_with_document_only_produces_intent_doc_only():
    graph = _build_test_graph()
    config = _fresh_config()

    await graph.ainvoke({"intent": "ambiguous"}, config=config)
    result = await graph.ainvoke(Command(resume="document_only"), config=config)

    assert "__interrupt__" not in result
    assert result == {"intent": "doc_only"}


@pytest.mark.asyncio
async def test_resuming_with_an_invalid_choice_raises_instead_of_silently_defaulting():
    """Defense in depth (the real barrier is ChatResumeRequest's Literal
    type at the API layer — see test_chat_resume_endpoint.py). Proves the
    node itself never silently maps an unrecognized value onto some default
    intent.
    """
    graph = _build_test_graph()
    config = _fresh_config()

    await graph.ainvoke({"intent": "ambiguous"}, config=config)
    with pytest.raises(ValueError, match="invalid ambiguous-intent choice"):
        await graph.ainvoke(Command(resume="both"), config=config)


@pytest.mark.asyncio
async def test_pending_interrupt_is_visible_via_get_state_before_resuming():
    """What app/core/concurrency.py::run_resume_chat_turn checks before ever
    calling Command(resume=...) — proven directly against the real graph
    rather than assumed.
    """
    graph = _build_test_graph()
    config = _fresh_config()

    await graph.ainvoke({"intent": "ambiguous"}, config=config)
    state = await graph.aget_state(config)

    assert any(task.interrupts for task in state.tasks)


@pytest.mark.asyncio
async def test_a_thread_with_no_pending_interrupt_has_no_pending_task():
    graph = _build_test_graph()
    config = _fresh_config()  # never invoked at all

    state = await graph.aget_state(config)

    assert not any(task.interrupts for task in state.tasks)
