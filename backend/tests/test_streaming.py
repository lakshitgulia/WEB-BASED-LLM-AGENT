import json

import pytest

from app.core.streaming import stream_chat_turn
from app.schemas import ChatRequest, Citation
from app.services.search_service import SearchResult


class _FakeGraph:
    """Stands in for the compiled LangGraph — astream(..., stream_mode="values")
    yields successive full-state snapshots, exactly like the real graph
    does after each node completes.
    """

    def __init__(self, snapshots):
        self._snapshots = snapshots

    async def astream(self, *args, **kwargs):
        for snapshot in self._snapshots:
            yield snapshot


def _parse_sse(raw_events: list[str]) -> list[tuple[str, dict]]:
    parsed = []
    for chunk in raw_events:
        lines = chunk.strip().split("\n")
        event = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        parsed.append((event, data))
    return parsed


@pytest.mark.asyncio
async def test_stream_emits_status_events_in_pipeline_order_then_done(mocker):
    mocker.patch("app.memory.chat_log.ensure_session", return_value="stream-session-id")

    snapshots = [
        {"prompt": "hi", "standalone_query": "hi", "keywords": ["hi"]},
        {"raw_results": [SearchResult(title="A", url="https://a.example", content="...")]},
        {"filtered_results": [], "ranked_results": [SearchResult(title="A", url="https://a.example", content="...")]},
        {"retrieved_chunks": []},
        {
            "answer": "Hello [1].",
            "citations": [Citation(index=1, url="https://a.example", title="A")],
            "ranked_results": [SearchResult(title="A", url="https://a.example", content="...")],
        },
    ]
    mocker.patch("app.core.streaming.get_graph", return_value=_FakeGraph(snapshots))

    events = [chunk async for chunk in stream_chat_turn(ChatRequest(message="hi"))]
    parsed = _parse_sse(events)

    kinds = [event for event, _ in parsed]
    assert kinds == ["status", "status", "status", "done"]
    assert parsed[0][1] == {"status": "Searching the web..."}
    assert parsed[1][1] == {"status": "Reading top results..."}  # fires on raw_results appearing
    assert parsed[2][1] == {"status": "Generating answer..."}  # fires on retrieved_chunks appearing

    done_payload = parsed[3][1]
    assert done_payload["answer"] == "Hello [1]."
    assert done_payload["citations"] == [{"index": 1, "url": "https://a.example", "title": "A", "snippet": None}]
    assert done_payload["sources_consulted"] == [{"rank": 1, "url": "https://a.example", "title": "A"}]
    assert done_payload["session_id"] == "stream-session-id"


@pytest.mark.asyncio
async def test_stream_error_event_is_generic_logs_the_real_exception_and_rolls_back_new_session(mocker, caplog):
    mocker.patch("app.memory.chat_log.ensure_session", return_value="stream-session-id")
    delete_if_empty = mocker.patch("app.memory.chat_log.delete_session_if_empty")

    class _BoomGraph:
        async def astream(self, *args, **kwargs):
            raise RuntimeError("search API down")
            yield  # pragma: no cover - makes this an async generator

    mocker.patch("app.core.streaming.get_graph", return_value=_BoomGraph())

    events = [chunk async for chunk in stream_chat_turn(ChatRequest(message="hi"))]
    parsed = _parse_sse(events)

    assert parsed[-1][0] == "error"
    # The client must never see raw provider/internal error text...
    assert parsed[-1][1] == {"code": "internal_error", "message": "Something went wrong. Please try again."}
    assert "search API down" not in "".join(events)
    # ...but the full exception is still recorded server-side.
    assert "search API down" in caplog.text
    delete_if_empty.assert_called_once_with("stream-session-id")


@pytest.mark.asyncio
async def test_stream_turns_a_graph_setup_failure_into_an_error_event_and_rolls_back(mocker):
    """get_graph() now builds the (async) checkpointer on first use, so it can
    fail — e.g. an unwired CHECKPOINTER_BACKEND. That must surface as an
    `error` event plus the new-session rollback, not an unhandled exception
    that kills the stream mid-response.
    """
    mocker.patch("app.memory.chat_log.ensure_session", return_value="stream-session-id")
    delete_if_empty = mocker.patch("app.memory.chat_log.delete_session_if_empty")
    mocker.patch("app.core.streaming.get_graph", side_effect=NotImplementedError("postgres not wired"))

    events = [chunk async for chunk in stream_chat_turn(ChatRequest(message="hi"))]
    parsed = _parse_sse(events)

    assert parsed[-1][0] == "error"
    delete_if_empty.assert_called_once_with("stream-session-id")


@pytest.mark.asyncio
async def test_stream_reports_a_spent_daily_quota_with_its_own_code_and_a_readable_message(mocker):
    from app.core.rate_limiter import DailyQuotaExceeded

    mocker.patch("app.memory.chat_log.ensure_session", return_value="stream-session-id")
    delete_if_empty = mocker.patch("app.memory.chat_log.delete_session_if_empty")

    class _QuotaGraph:
        async def astream(self, *args, **kwargs):
            raise DailyQuotaExceeded("generation", 20, 3600)
            yield  # pragma: no cover

    mocker.patch("app.core.streaming.get_graph", return_value=_QuotaGraph())

    events = [chunk async for chunk in stream_chat_turn(ChatRequest(message="hi"))]
    code_and_message = _parse_sse(events)[-1]

    assert code_and_message[0] == "error"
    assert code_and_message[1]["code"] == "daily_quota_exhausted"
    assert "daily limit" in code_and_message[1]["message"] and "midnight Pacific" in code_and_message[1]["message"]
    delete_if_empty.assert_called_once_with("stream-session-id")  # a refused turn leaves no empty session behind
