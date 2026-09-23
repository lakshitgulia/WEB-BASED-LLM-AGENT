import asyncio
import uuid

from langgraph.types import Command

from app.config import get_settings
from app.graph.pipeline import get_graph, run
from app.graph.state import AttachmentInput
from app.memory import chat_log
from app.schemas import ChatChoicePrompt, ChatRequest, ChatResponse, consulted_sources


class NoPendingAmbiguousChoice(Exception):
    """Raised by run_resume_chat_turn when session_id names a thread that is
    not currently paused on either of this phase's two binary asks — DPR
    §20.6/v11's ambiguous-intent ask (app/graph/nodes.py::ask_web_or_doc_node)
    or DPR §20.6's search-failure document-fallback offer
    (report_search_failure_node) — an unknown session_id, an
    already-completed turn, or a turn that was never paused at all. Mapped
    to HTTP 404 by app/main.py's POST /chat/resume. Name kept as-is (not
    "NoPendingChoice") since it was already established by Workstream D
    before Workstream F added its own pause point — still accurate, just
    no longer describing the only kind of pending choice.

    This check exists because LangGraph's own Command(resume=...) semantics
    are NOT an error on their own for either case (live-verified, not
    assumed): resuming an unknown thread_id silently starts a brand-new
    paused run instead of resuming anything, and resuming an
    already-completed thread silently replays its last cached final result.
    Neither is what a request naming the wrong or stale session_id should
    get back.
    """


def _ambiguous_choice_prompt(result: dict) -> ChatChoicePrompt | None:
    """None on a normal completed graph result. Set when the graph paused
    mid-turn on interrupt() — either DPR §20.6/v11's ask_web_or_doc_node or
    §20.6's report_search_failure_node, both of which produce the same
    {"question": ..., "options": [...]} interrupt-value shape (see
    ChatChoicePrompt) — LangGraph surfaces this as a '__interrupt__' key in
    the dict graph.ainvoke() returns, alongside whatever state earlier
    nodes already produced this turn (live-verified directly against this
    project's installed langgraph, not assumed — see
    tests/test_ask_web_or_doc_node.py / tests/test_pipeline_integration.py).
    """
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    return ChatChoicePrompt(**interrupts[0].value)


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


async def run_attachment_chat_turn(message: str, session_id: str | None, attachment: AttachmentInput) -> ChatResponse:
    """Phase 9 Workstream A — the POST /chat/attachment counterpart to
    run_chat_turn above. Deliberately thin: it reuses begin_turn/abort_turn
    and graph/pipeline.py::run() exactly as run_chat_turn does, the only
    difference being the `attachment` passed through to run() and
    `ingested_via` read back out of the result, so the two entrypoints never
    duplicate the actual graph-invocation logic.

    Phase 9 Workstream D (DPR §20.6/v11): once app/graph/pipeline.py's
    central routing wires ask_web_or_doc_node onto the ambiguous-intent
    branch, `run()` can come back PAUSED instead of finished — this turn hit
    the "ask, don't guess" rule and is waiting on the user's binary choice.
    That is not a failure (abort_turn must NOT run — a brand-new session
    must survive so POST /chat/resume has something to resume), and it is
    not a normal answer either, so the response carries `awaiting_choice`
    with empty answer/citations/sources_consulted placeholders instead.
    """
    request = ChatRequest(message=message, session_id=session_id)
    session_id, turn_id, is_new_session = begin_turn(request)
    try:
        result = await run(request.message, session_id=session_id, turn_id=turn_id, attachment=attachment)
    except Exception:
        abort_turn(session_id, is_new_session)
        raise

    awaiting_choice = _ambiguous_choice_prompt(result)
    if awaiting_choice is not None:
        return ChatResponse(
            answer="",
            citations=[],
            sources_consulted=[],
            session_id=session_id,
            awaiting_choice=awaiting_choice,
        )
    return ChatResponse(
        answer=result["answer"],
        citations=result["citations"],
        sources_consulted=consulted_sources(result["ranked_results"]),
        session_id=session_id,
        ingested_via=result.get("ingested_via"),
    )


async def run_resume_chat_turn(session_id: str, choice: str) -> ChatResponse:
    """POST /chat/resume's entry point (Phase 9 Workstream D, DPR §20.6/v11).
    Resumes the SAME paused graph run keyed by session_id — the graph
    checkpointer's thread_id is the session_id (see
    app/graph/pipeline.py::run) — via Command(resume=choice), continuing
    exactly where ask_web_or_doc_node's interrupt() left off. Deliberately
    NOT a fresh graph.ainvoke() with a new input and NOT a new turn_id: DPR
    §20.6/v11's own word is "resuming" — this is the SAME turn continuing,
    not a new question the user has to re-ask (which would mean
    re-uploading their file).

    Raises NoPendingAmbiguousChoice (mapped to HTTP 404 by app/main.py) if
    this session_id is not actually paused on a pending interrupt right now
    — see that exception's docstring for why this check can't be skipped.
    """
    graph = await get_graph()
    config = {"configurable": {"thread_id": session_id}}

    state = await graph.aget_state(config)
    if not any(task.interrupts for task in state.tasks):
        raise NoPendingAmbiguousChoice(session_id)

    result = await graph.ainvoke(Command(resume=choice), config=config)

    awaiting_choice = _ambiguous_choice_prompt(result)
    if awaiting_choice is not None:
        # Shouldn't happen for this node (one interrupt() call per run), but
        # stay honest rather than assume, and surface it exactly like the
        # original pause rather than crash on a missing "answer" key.
        return ChatResponse(
            answer="",
            citations=[],
            sources_consulted=[],
            session_id=session_id,
            awaiting_choice=awaiting_choice,
        )
    return ChatResponse(
        answer=result["answer"],
        citations=result["citations"],
        sources_consulted=consulted_sources(result["ranked_results"]),
        session_id=session_id,
        ingested_via=result.get("ingested_via"),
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
