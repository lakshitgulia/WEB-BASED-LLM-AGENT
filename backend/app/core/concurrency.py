import asyncio
import uuid

from app.config import get_settings
from app.graph.pipeline import run
from app.memory import chat_log
from app.schemas import ChatRequest, ChatResponse, SourceConsulted


async def run_chat_turn(request: ChatRequest) -> ChatResponse:
    """Run one full graph turn end to end — the single unit of work shared
    by both POST /chat and POST /chat/batch, so there's exactly one place
    that resolves a session_id and invokes the graph.

    If the session was newly created for this call and the graph then
    fails, the just-created (empty, message-less) session row is rolled
    back rather than left orphaned in the database — see
    chat_log.delete_session_if_empty.
    """
    is_new_session = request.session_id is None
    # Title is set once, at creation, from the first message — matches the
    # "short auto-generated title" the sidebar has always shown; capped so
    # a long first message doesn't blow out the session list's row width.
    title = request.message[:60] if is_new_session else None
    session_id = chat_log.ensure_session(request.session_id, title=title)
    turn_id = uuid.uuid4().hex
    try:
        result = await run(request.message, session_id=session_id, turn_id=turn_id)
    except Exception:
        if is_new_session:
            chat_log.delete_session_if_empty(session_id)
        raise
    sources_consulted = [
        SourceConsulted(rank=rank, url=result.url, title=result.title)
        for rank, result in enumerate(result["ranked_results"], start=1)
    ]
    return ChatResponse(
        answer=result["answer"],
        citations=result["citations"],
        sources_consulted=sources_consulted,
        session_id=session_id,
    )


async def run_batch(requests: list[ChatRequest], concurrency_limit: int | None = None) -> list[ChatResponse]:
    """Run multiple chat turns concurrently, bounded by an asyncio.Semaphore
    (DPR §10) so a burst of prompts can't collectively blow the Gemini/
    Tavily quotas shared by every user. Returns one result per request, in
    the SAME ORDER submitted (asyncio.gather's own ordering guarantee),
    regardless of which finishes first.

    Each request runs run_chat_turn() — the full graph, independently, end
    to end. Nothing here shares state between requests beyond the
    semaphore itself (a plain counter, not chat data): each call resolves
    its own session_id and gets its own GraphState, so different sessions'
    chat_history, contextualization output, retrieved chunks, and
    citations never mix. (Cross-request isolation is what
    test_batch_endpoint.py's concurrency test actually proves under load,
    rather than just asserting this by design.)
    """
    limit = concurrency_limit if concurrency_limit is not None else get_settings().BATCH_CONCURRENCY_LIMIT
    semaphore = asyncio.Semaphore(limit)

    async def _bounded(request: ChatRequest) -> ChatResponse:
        async with semaphore:
            return await run_chat_turn(request)

    return await asyncio.gather(*(_bounded(request) for request in requests))
