from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_list_sessions_returns_the_chat_log_data(mocker):
    mocker.patch(
        "app.memory.chat_log.list_sessions",
        return_value=[
            {"session_id": "s2", "title": "Newer", "updated_at": datetime(2026, 1, 2, tzinfo=timezone.utc)},
            {"session_id": "s1", "title": "Older", "updated_at": datetime(2026, 1, 1, tzinfo=timezone.utc)},
        ],
    )

    response = client.get("/sessions")

    assert response.status_code == 200
    body = response.json()
    assert [s["session_id"] for s in body] == ["s2", "s1"]
    assert body[0]["title"] == "Newer"
