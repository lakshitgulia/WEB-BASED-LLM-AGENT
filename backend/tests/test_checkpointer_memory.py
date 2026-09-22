import asyncio

from langchain_core.embeddings import DeterministicFakeEmbedding
from langgraph.checkpoint.memory import InMemorySaver

from app.schemas import AnswerWithCitations, Citation, StandaloneQuery
from app.services.search_service import SearchResult

RAW_RESULTS = [
    SearchResult(
        title="Quantum Computing Applications in Cryptography",
        url="https://example.com/quantum-crypto",
        content=(
            "Quantum computing applications in cryptography allow breaking "
            "classical encryption schemes using quantum algorithms for "
            "applications in quantum computing."
        ),
    ),
]


class RecordingContextLLM:
    """Records every prompt it's asked to contextualize and always returns a
    fixed rewrite — turn 1 should never call this (no history yet); turn 2
    should, and the recorded prompt is what proves history propagated.
    """

    def __init__(self):
        self.received_prompts: list[str] = []

    def invoke(self, prompt):
        self.received_prompts.append(prompt)
        return StandaloneQuery(standalone_query="Which application from the prior answer is closest to commercial reality?")


class FixedGenerationLLM:
    def invoke(self, prompt):
        return AnswerWithCitations(
            answer="Quantum computing is used in cryptography [1].",
            citations=[Citation(index=1, url="https://example.com/quantum-crypto", title="Quantum Computing Applications in Cryptography")],
        )


def test_second_invoke_on_same_thread_id_sees_first_turns_history(mocker):
    from app.graph.pipeline import build_graph

    mocker.patch("app.services.search_service.search", return_value=RAW_RESULTS)
    mocker.patch(
        "app.services.embedding_service._build_embeddings",
        return_value=DeterministicFakeEmbedding(size=32),
    )
    mocker.patch("app.services.llm_service._build_llm", return_value=FixedGenerationLLM())
    mocker.patch("app.memory.chat_log.append_message")  # chat_log has its own round-trip tests

    context_llm = RecordingContextLLM()
    mocker.patch("app.services.contextualization_service._build_llm", return_value=context_llm)

    checkpointer = InMemorySaver()
    graph = build_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "thread-abc"}}

    turn1_prompt = "What are the main applications of quantum computing?"
    turn1_result = asyncio.run(
        graph.ainvoke({"prompt": turn1_prompt, "session_id": "thread-abc", "turn_id": "turn-1", "gemini_only": True}, config=config)
    )

    # Turn 1: no history yet — contextualization must skip the LLM entirely.
    assert context_llm.received_prompts == []
    assert turn1_result["standalone_query"] == turn1_prompt
    assert turn1_result["answer"]

    turn2_prompt = "Which of those is closest to commercial reality right now?"
    turn2_result = asyncio.run(
        graph.ainvoke({"prompt": turn2_prompt, "session_id": "thread-abc", "turn_id": "turn-2", "gemini_only": True}, config=config)
    )

    # Turn 2: the checkpointer must have carried turn 1's Human+AI messages
    # forward, so contextualization is now called, and the prompt it
    # receives must actually contain turn 1's content.
    assert len(context_llm.received_prompts) == 1
    rendered_prompt = context_llm.received_prompts[0]
    assert turn1_prompt in rendered_prompt
    assert "Quantum computing is used in cryptography" in rendered_prompt
    assert turn2_prompt in rendered_prompt
    assert turn2_result["standalone_query"] == "Which application from the prior answer is closest to commercial reality?"


def test_different_thread_ids_do_not_share_history(mocker):
    from app.graph.pipeline import build_graph

    mocker.patch("app.services.search_service.search", return_value=RAW_RESULTS)
    mocker.patch(
        "app.services.embedding_service._build_embeddings",
        return_value=DeterministicFakeEmbedding(size=32),
    )
    mocker.patch("app.services.llm_service._build_llm", return_value=FixedGenerationLLM())
    mocker.patch("app.memory.chat_log.append_message")

    context_llm = RecordingContextLLM()
    mocker.patch("app.services.contextualization_service._build_llm", return_value=context_llm)

    checkpointer = InMemorySaver()
    graph = build_graph(checkpointer=checkpointer)

    asyncio.run(
        graph.ainvoke(
            {"prompt": "What are the main applications of quantum computing?", "session_id": "thread-A", "turn_id": "t1", "gemini_only": True},
            config={"configurable": {"thread_id": "thread-A"}},
        )
    )

    # A fresh thread_id must start with empty history, regardless of what
    # thread-A just accumulated.
    result = asyncio.run(
        graph.ainvoke(
            {"prompt": "Some unrelated question", "session_id": "thread-B", "turn_id": "t1", "gemini_only": True},
            config={"configurable": {"thread_id": "thread-B"}},
        )
    )

    assert context_llm.received_prompts == []  # never called for thread-B either — it has no history
    assert result["standalone_query"] == "Some unrelated question"
