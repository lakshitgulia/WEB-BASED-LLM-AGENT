import json
import uuid
from collections.abc import AsyncIterator

from app.graph.pipeline import get_graph
from app.memory import chat_log
from app.schemas import ChatRequest

# Maps "this GraphState key just appeared" -> the status text the frontend
# shows for that stage (see frontend/src/hooks/useChat.js). GraphState keys
# are added incrementally, one node's output at a time (graph/nodes.py), so
# the first snapshot containing a given key IS that node's completion —
# real pipeline state, not a timed guess.
_STATUS_FOR_KEY = [
    ("raw_results", "Reading top results..."),
    ("retrieved_chunks", "Generating answer..."),
]


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def stream_chat_turn(request: ChatRequest) -> AsyncIterator[str]:
    """Server-Sent Events version of run_chat_turn (core/concurrency.py):
    same graph, same session/turn handling, same orphaned-session rollback
    on failure — but yields a `status` event as each real pipeline stage
    completes, instead of returning only the final result. SSE (not
    WebSocket) because this channel is one-way (server -> client) and
    request-scoped: no client->server messages are needed mid-turn, and SSE
    rides plain HTTP, so it needs no extra infrastructure beyond what
    `/chat` already uses.
    """
    is_new_session = request.session_id is None
    title = request.message[:60] if is_new_session else None
    session_id = chat_log.ensure_session(request.session_id, title=title)
    turn_id = uuid.uuid4().hex

    yield _sse("status", {"status": "Searching the web..."})

    seen_keys: set[str] = set()
    final_state = None
    try:
        async for state in get_graph().astream(
            {"prompt": request.message, "session_id": session_id, "turn_id": turn_id},
            config={"configurable": {"thread_id": session_id}},
            stream_mode="values",
        ):
            final_state = state
            for key, status_text in _STATUS_FOR_KEY:
                if key in state and key not in seen_keys:
                    seen_keys.add(key)
                    yield _sse("status", {"status": status_text})
    except Exception as exc:
        if is_new_session:
            chat_log.delete_session_if_empty(session_id)
        yield _sse("error", {"message": str(exc)})
        return

    sources_consulted = [
        {"rank": rank, "url": result.url, "title": result.title}
        for rank, result in enumerate(final_state["ranked_results"], start=1)
    ]
    yield _sse(
        "done",
        {
            "answer": final_state["answer"],
            "citations": [c.model_dump() for c in final_state["citations"]],
            "sources_consulted": sources_consulted,
            "session_id": session_id,
        },
    )
