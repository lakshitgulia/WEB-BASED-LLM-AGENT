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
    assert done_payload["citations"] == [{"index": 1, "url": "https://a.example", "title": "A"}]
    assert done_payload["sources_consulted"] == [{"rank": 1, "url": "https://a.example", "title": "A"}]
    assert done_payload["session_id"] == "stream-session-id"


@pytest.mark.asyncio
async def test_stream_emits_error_event_and_rolls_back_new_session_on_failure(mocker):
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
    assert "search API down" in parsed[-1][1]["message"]
    delete_if_empty.assert_called_once_with("stream-session-id")
