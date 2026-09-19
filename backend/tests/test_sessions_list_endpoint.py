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


def test_rename_session_updates_the_title_and_returns_the_session(mocker):
    rename = mocker.patch(
        "app.memory.chat_log.rename_session",
        return_value={"session_id": "s1", "title": "Renamed", "updated_at": datetime(2026, 1, 1, tzinfo=timezone.utc)},
    )

    response = client.patch("/sessions/s1", json={"title": "  Renamed  "})

    assert response.status_code == 200
    assert response.json()["title"] == "Renamed"
    rename.assert_called_once_with("s1", "Renamed")  # surrounding whitespace is stripped before it's stored


def test_rename_session_404s_for_an_unknown_session(mocker):
    mocker.patch("app.memory.chat_log.rename_session", return_value=None)
    assert client.patch("/sessions/nope", json={"title": "x"}).status_code == 404


def test_rename_session_rejects_blank_missing_and_overlong_titles(mocker):
    rename = mocker.patch("app.memory.chat_log.rename_session")
    assert client.patch("/sessions/s1", json={"title": "   "}).status_code == 422
    assert client.patch("/sessions/s1", json={}).status_code == 422
    assert client.patch("/sessions/s1", json={"title": "x" * 121}).status_code == 422
    rename.assert_not_called()
