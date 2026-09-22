"""Regression guard for the async/sqlite checkpointer defect (Phase 7).

The bug: get_checkpointer() returned the SYNC SqliteSaver for
CHECKPOINTER_BACKEND=sqlite, but every chat route drives the graph with the
async ainvoke/astream — so /chat, /chat/batch and /chat/stream all failed
with "The SqliteSaver does not support async methods". It went unnoticed
because every other test uses the in-memory saver, and docker-compose.yml
sets sqlite. These tests run the REAL StateGraph and the REAL FastAPI routes
against a real sqlite file (only Tavily/Gemini are faked), so that
combination can never regress silently again.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import Settings
from app.main import app
from app.memory.checkpointer import close_checkpointer, get_checkpointer
from app.schemas import StandaloneQuery
from tests.test_checkpointer_memory import RAW_RESULTS, FixedGenerationLLM, RecordingContextLLM


@pytest.fixture
def sqlite_backend(mocker, tmp_path):
    """CHECKPOINTER_BACKEND=sqlite against a throwaway file, external
    services faked. Returns the recording contextualization LLM: turn 1 of a
    thread must never call it (no history), a follow-up must.

    These tests deliberately run the REAL, default (gateway-enabled) node
    path — not gemini_only — since the whole point of this file is "the
    REAL StateGraph and the REAL FastAPI routes" (see module docstring).
    So the fake here mocks app.llm_gateway.dispatch.generate_structured
    (what that default path actually calls), not the old Gemini-only
    _build_llm seam.
    """
    asyncio.run(close_checkpointer())  # drop any saver cached by an earlier test
    settings = Settings(CHECKPOINTER_BACKEND="sqlite", CHECKPOINTER_SQLITE_PATH=str(tmp_path / "ckpt.db"))
    mocker.patch("app.memory.checkpointer.get_settings", return_value=settings)
    mocker.patch("app.services.search_service.search", return_value=RAW_RESULTS)
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=DeterministicFakeEmbedding(size=32))
    mocker.patch("app.memory.chat_log.append_message")

    generation_llm = FixedGenerationLLM()
    context_llm = RecordingContextLLM()

    def fake_generate_structured(prompt, schema, router=None):
        return context_llm.invoke(prompt) if schema is StandaloneQuery else generation_llm.invoke(prompt)

    mocker.patch("app.llm_gateway.dispatch.generate_structured", side_effect=fake_generate_structured)
    yield context_llm
    asyncio.run(close_checkpointer())


TURN1 = "What are the main applications of quantum computing?"
TURN2 = "Which of those is closest to commercial reality right now?"


def _input(prompt, thread_id, turn_id):
    return {"prompt": prompt, "session_id": thread_id, "turn_id": turn_id}


@pytest.mark.asyncio
async def test_real_graph_runs_under_sqlite_and_a_follow_up_sees_turn_1_history(sqlite_backend):
    from app.graph.pipeline import build_graph

    saver = await get_checkpointer()
    assert type(saver).__name__ == "AsyncSqliteSaver"  # the sync SqliteSaver is the bug

    graph = build_graph(saver)
    config = {"configurable": {"thread_id": "t1"}}
    turn1 = await graph.ainvoke(_input(TURN1, "t1", "a"), config=config)  # raised before the fix
    assert turn1["answer"]
    assert sqlite_backend.received_prompts == []

    await graph.ainvoke(_input(TURN2, "t1", "b"), config=config)
    assert len(sqlite_backend.received_prompts) == 1
    assert "Quantum computing is used in cryptography" in sqlite_backend.received_prompts[0]


@pytest.mark.asyncio
async def test_sqlite_history_survives_a_restart(sqlite_backend, tmp_path):
    """The point of choosing sqlite over memory (DPR §4.1): conversation state
    outlives the process. Simulate a restart = close the saver, build a fresh
    one against the same file, and continue the same thread.
    """
    from app.graph.pipeline import build_graph

    config = {"configurable": {"thread_id": "t2"}}
    await build_graph(await get_checkpointer()).ainvoke(_input(TURN1, "t2", "a"), config=config)

    await close_checkpointer()
    assert (tmp_path / "ckpt.db").exists()

    await build_graph(await get_checkpointer()).ainvoke(_input(TURN2, "t2", "b"), config=config)
    assert len(sqlite_backend.received_prompts) == 1
    assert "Quantum computing is used in cryptography" in sqlite_backend.received_prompts[0]


def test_every_chat_route_and_session_delete_work_under_sqlite(sqlite_backend, mocker):
    mocker.patch(
        "app.memory.chat_log.ensure_session",
        side_effect=lambda session_id=None, **kwargs: session_id or "s-http",
    )
    delete_chat_log = mocker.patch("app.memory.chat_log.delete_session")

    with TestClient(app) as client:  # `with` also exercises the lifespan shutdown (closes the sqlite connection)
        r = client.post("/chat", json={"message": TURN1})
        assert r.status_code == 200, r.text
        assert sqlite_backend.received_prompts == []

        r = client.post("/chat", json={"message": TURN2, "session_id": "s-http"})
        assert r.status_code == 200, r.text
        assert len(sqlite_backend.received_prompts) == 1

        with client.stream("POST", "/chat/stream", json={"message": TURN2, "session_id": "s-http"}) as stream:
            raw = "".join(stream.iter_text())
        assert "event: done" in raw and "event: error" not in raw, raw
        assert len(sqlite_backend.received_prompts) == 2

        r = client.post("/chat/batch", json={"requests": [{"message": TURN1, "session_id": "s-batch"}]})
        assert r.status_code == 200, r.text

        # DELETE must actually wipe the thread's checkpoints (adelete_thread),
        # not just the chat log: a follow-up afterwards is a fresh first turn,
        # so contextualization is NOT called again.
        r = client.delete("/sessions/s-http")
        assert r.status_code == 200, r.text
        delete_chat_log.assert_called_once_with("s-http")
        r = client.post("/chat", json={"message": TURN2, "session_id": "s-http"})
        assert r.status_code == 200, r.text
        assert len(sqlite_backend.received_prompts) == 2
