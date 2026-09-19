import asyncio
import uuid

from app.config import get_settings
from app.graph.pipeline import run
from app.memory import chat_log
from app.schemas import ChatRequest, ChatResponse, consulted_sources


def begin_turn(request: ChatRequest) -> tuple[str, str, bool]:
    """Resolve the session for one turn and mint its turn id — the one place
    both /chat (below) and /chat/stream (core/streaming.py) do this.
    Returns (session_id, turn_id, is_new_session).

    A brand-new session gets its title here, once, from the first message —
    the "short auto-generated title" the sidebar shows, capped so a long
    first message doesn't blow out a session-list row.
    """
    is_new_session = request.session_id is None
    title = request.message[:60] if is_new_session else None
    session_id = chat_log.ensure_session(request.session_id, title=title)
    return session_id, uuid.uuid4().hex, is_new_session


def abort_turn(session_id: str, is_new_session: bool) -> None:
    """A turn's graph run failed: roll back the just-created (empty,
    message-less) session row rather than leave it orphaned in the database
    — see chat_log.delete_session_if_empty. A follow-up in an EXISTING
    session is never touched.
    """
    if is_new_session:
        chat_log.delete_session_if_empty(session_id)


async def run_chat_turn(request: ChatRequest) -> ChatResponse:
    """Run one full graph turn end to end — the single unit of work shared
    by both POST /chat and POST /chat/batch.
    """
    session_id, turn_id, is_new_session = begin_turn(request)
    try:
        result = await run(request.message, session_id=session_id, turn_id=turn_id)
    except Exception:
        abort_turn(session_id, is_new_session)
        raise
    return ChatResponse(
        answer=result["answer"],
        citations=result["citations"],
        sources_consulted=consulted_sources(result["ranked_results"]),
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
