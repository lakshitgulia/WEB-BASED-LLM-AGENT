from fastapi.testclient import TestClient

from app.main import app
from app.schemas import Citation
from app.services.search_service import SearchResult

client = TestClient(app)


def test_chat_creates_a_new_session_and_returns_it(mocker):
    mocker.patch("app.memory.chat_log.ensure_session", return_value="new-session-id")
    mocker.patch(
        "app.core.concurrency.run",
        return_value={
            "answer": "Paris is the capital of France [1].",
            "citations": [Citation(index=1, url="https://geo.example", title="Geo")],
            "ranked_results": [SearchResult(title="Geo", url="https://geo.example", content="...")],
        },
    )

    response = client.post("/chat", json={"message": "What is the capital of France?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Paris is the capital of France [1]."
    assert body["citations"] == [{"index": 1, "url": "https://geo.example", "title": "Geo", "snippet": None}]
    assert body["sources_consulted"] == [{"rank": 1, "url": "https://geo.example", "title": "Geo"}]
    assert body["session_id"] == "new-session-id"


def test_chat_continues_an_existing_session(mocker):
    ensure_session = mocker.patch("app.memory.chat_log.ensure_session", return_value="existing-session-id")
    run_mock = mocker.patch(
        "app.core.concurrency.run",
        return_value={"answer": "Follow-up answer.", "citations": [], "ranked_results": []},
    )

    response = client.post("/chat", json={"message": "and what about its population?", "session_id": "existing-session-id"})

    assert response.status_code == 200
    assert response.json()["session_id"] == "existing-session-id"
    ensure_session.assert_called_once_with("existing-session-id", title=None)
    run_mock.assert_called_once()
    assert run_mock.call_args.kwargs["session_id"] == "existing-session-id"


def test_chat_requires_a_message_field():
    response = client.post("/chat", json={})
    assert response.status_code == 422


def test_get_session_history_returns_messages_and_citations(mocker):
    from datetime import datetime, timezone

    mocker.patch(
        "app.memory.chat_log.get_history",
        return_value=[
            {
                "message_id": "m1",
                "role": "user",
                "content": "hi",
                "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "citations": [],
                "sources_consulted": [],
            },
            {
                "message_id": "m2",
                "role": "assistant",
                "content": "hello [1]",
                "created_at": datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
                "citations": [{"citation_id": "c1", "url": "https://example.com", "title": "Example", "snippet": None}],
                "sources_consulted": [
                    {"consulted_source_id": "s1", "rank": 1, "url": "https://example.com", "title": "Example"}
                ],
            },
        ],
    )

    response = client.get("/sessions/some-session/history")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    assert body[0]["role"] == "user"
    assert body[1]["citations"][0]["url"] == "https://example.com"


def test_delete_session_clears_checkpointer_thread_and_chat_log(mocker):
    delete_thread = mocker.AsyncMock()
    mocker.patch("app.main.get_checkpointer", return_value=mocker.Mock(adelete_thread=delete_thread))
    delete_session = mocker.patch("app.memory.chat_log.delete_session")

    response = client.delete("/sessions/some-session")

    assert response.status_code == 200
    assert response.json() == {"status": "deleted", "session_id": "some-session"}
    delete_thread.assert_called_once_with("some-session")
    delete_session.assert_called_once_with("some-session")
