"""Phase 8 wiring: generate_node and query_contextualization_node must call
the Phase 8 gateway (app/llm_gateway/dispatch.py) by default, and the
original, unmodified Gemini-only path only when state["gemini_only"] is
True (the eval harness — see app/graph/state.py for why that split exists).
"""

from app.graph.nodes import generate_node, query_contextualization_node
from app.schemas import AnswerWithCitations, Citation, StandaloneQuery
from app.services.embedding_service import RetrievedChunk

ANSWER = AnswerWithCitations(answer="Paris is the capital of France [1].", citations=[Citation(index=1, url="https://geo.example", title="Geo")])
CHUNKS = [RetrievedChunk(text="Paris is the capital of France.", url="https://geo.example", title="Geo")]


# --- generate_node ------------------------------------------------------------------------


def test_generate_node_uses_the_gateway_by_default(mocker):
    dispatch_call = mocker.patch("app.llm_gateway.dispatch.generate_structured", return_value=ANSWER)
    old_path = mocker.patch("app.services.llm_service.generate_answer")

    result = generate_node({"standalone_query": "What is the capital of France?", "retrieved_chunks": CHUNKS, "keywords": ["capital"]})

    assert result == {"answer": ANSWER.answer, "citations": ANSWER.citations}
    old_path.assert_not_called()
    assert dispatch_call.call_count == 1
    (prompt, schema), _ = dispatch_call.call_args
    assert schema is AnswerWithCitations
    assert "What is the capital of France?" in prompt
    assert "Paris is the capital of France." in prompt  # the retrieved chunk's text reached the prompt


def test_generate_node_uses_the_old_gemini_only_path_when_flagged(mocker):
    dispatch_call = mocker.patch("app.llm_gateway.dispatch.generate_structured")
    old_path = mocker.patch("app.services.llm_service.generate_answer", return_value=ANSWER)

    result = generate_node({"standalone_query": "q", "retrieved_chunks": CHUNKS, "keywords": [], "gemini_only": True})

    assert result == {"answer": ANSWER.answer, "citations": ANSWER.citations}
    dispatch_call.assert_not_called()
    old_path.assert_called_once_with("q", CHUNKS, keywords=[])


def test_generate_node_gateway_path_sends_the_same_prompt_the_old_path_would(mocker):
    """The gateway path must not diverge from the tested Gemini-only
    prompt — both ultimately call llm_service.build_prompt.
    """
    from app.services.llm_service import build_prompt

    expected = build_prompt("q", CHUNKS, keywords=["x"])
    dispatch_call = mocker.patch("app.llm_gateway.dispatch.generate_structured", return_value=ANSWER)

    generate_node({"standalone_query": "q", "retrieved_chunks": CHUNKS, "keywords": ["x"]})

    (prompt, _schema), _ = dispatch_call.call_args
    assert prompt == expected


# --- query_contextualization_node ----------------------------------------------------------


def test_query_contextualization_node_skips_the_llm_entirely_with_no_history(mocker):
    dispatch_call = mocker.patch("app.llm_gateway.dispatch.generate_structured")
    old_path = mocker.patch("app.services.contextualization_service.contextualize")

    result = query_contextualization_node({"prompt": "hi", "chat_history": []})

    assert result == {"standalone_query": "hi"}
    dispatch_call.assert_not_called()
    old_path.assert_not_called()


def test_query_contextualization_node_uses_the_gateway_by_default(mocker):
    from langchain_core.messages import AIMessage, HumanMessage

    dispatch_call = mocker.patch("app.llm_gateway.dispatch.generate_structured", return_value=StandaloneQuery(standalone_query="How tall is the Eiffel Tower?"))
    old_path = mocker.patch("app.services.contextualization_service.contextualize")
    history = [HumanMessage(content="What is the Eiffel Tower?"), AIMessage(content="A landmark in Paris.")]

    result = query_contextualization_node({"prompt": "How tall is it?", "chat_history": history})

    assert result == {"standalone_query": "How tall is the Eiffel Tower?"}
    old_path.assert_not_called()
    (prompt, schema), _ = dispatch_call.call_args
    assert schema is StandaloneQuery
    assert "How tall is it?" in prompt
    assert "What is the Eiffel Tower?" in prompt  # history reached the prompt


def test_query_contextualization_node_uses_the_old_gemini_only_path_when_flagged(mocker):
    from langchain_core.messages import AIMessage, HumanMessage

    dispatch_call = mocker.patch("app.llm_gateway.dispatch.generate_structured")
    old_path = mocker.patch("app.services.contextualization_service.contextualize", return_value="How tall is the Eiffel Tower?")
    history = [HumanMessage(content="What is the Eiffel Tower?"), AIMessage(content="A landmark in Paris.")]

    result = query_contextualization_node({"prompt": "How tall is it?", "chat_history": history, "gemini_only": True})

    assert result == {"standalone_query": "How tall is the Eiffel Tower?"}
    dispatch_call.assert_not_called()
    old_path.assert_called_once_with("How tall is it?", history)
