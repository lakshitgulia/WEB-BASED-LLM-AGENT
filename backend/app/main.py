import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.concurrency import (
    NoPendingAmbiguousChoice,
    run_attachment_chat_turn,
    run_batch,
    run_chat_turn,
    run_resume_chat_turn,
)
from app.core.rate_limiter import DailyQuotaExceeded
from app.core.streaming import stream_chat_turn
from app.graph.state import AttachmentInput
from app.memory import chat_log
from app.memory.checkpointer import close_checkpointer, get_checkpointer
from app.schemas import (
    ChatBatchRequest,
    ChatRequest,
    ChatResponse,
    ChatResumeRequest,
    MessageOut,
    SessionOut,
    SessionRename,
)
from app.services.embedding_service import EmbeddingUnavailable


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield
    await close_checkpointer()


logger = logging.getLogger(__name__)


app = FastAPI(title="Web-Grounded RAG Assistant", lifespan=lifespan)


@app.exception_handler(DailyQuotaExceeded)
async def daily_quota_exceeded_handler(_request: Request, exc: DailyQuotaExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"code": "daily_quota_exhausted", "detail": exc.user_message},
        headers={"Retry-After": str(int(exc.resets_in_seconds) + 1)},
    )


@app.exception_handler(EmbeddingUnavailable)
async def embedding_unavailable_handler(_request: Request, exc: EmbeddingUnavailable) -> JSONResponse:
    logger.error("no embedding provider could serve the turn", exc_info=exc)
    return JSONResponse(status_code=503, content={"code": "search_unavailable", "detail": exc.user_message})


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    return await run_chat_turn(request)


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """SSE variant of /chat — see core/streaming.py. Same graph, same
    result; the frontend uses this for real pipeline-stage status instead
    of the fixed POST /chat response.
    """
    return StreamingResponse(stream_chat_turn(request), media_type="text/event-stream")


@app.post("/chat/batch", response_model=list[ChatResponse])
async def chat_batch(batch: ChatBatchRequest) -> list[ChatResponse]:
    return await run_batch(batch.requests)


@app.post("/chat/attachment", response_model=ChatResponse)
async def chat_attachment(
    file: UploadFile = File(...),
    message: str = Form(default=""),
    session_id: str | None = Form(default=None),
) -> ChatResponse:
    """DPR §10's Phase 9 open item, resolved: a new, additive route for a
    file-attachment turn. Empty `message` is valid (DPR §20.2's no-prompt
    flow — a later workstream's job to fully route; this endpoint only
    needs to accept and thread it through). Does not touch /chat,
    /chat/stream, or /chat/batch.
    """
    data = await file.read()
    attachment: AttachmentInput = {
        "filename": file.filename or "",
        "content_type": file.content_type or "application/octet-stream",
        "data": data,
    }
    return await run_attachment_chat_turn(message, session_id, attachment)


@app.post("/chat/resume", response_model=ChatResponse)
async def chat_resume(request: ChatResumeRequest) -> ChatResponse:
    """DPR §20.6/v11, Phase 9 Workstreams D and F — resumes a turn that POST
    /chat/attachment paused on either of this phase's two binary asks (see
    ChatResponse.awaiting_choice): D's ambiguous-intent ask
    (app/graph/nodes.py::ask_web_or_doc_node) or F's search-failure
    document-fallback offer (report_search_failure_node). Continues that
    SAME turn rather than starting a new one, regardless of which pause
    point it's resuming. `choice` is restricted to exactly four literal
    values across both pause points by ChatResumeRequest itself (never
    "both", never free text) — whichever node is actually paused further
    validates the value is one of *its own* two choices (see each node's
    own ValueError), so a value meant for the other pause point is still
    rejected, just one layer in.
    """
    try:
        return await run_resume_chat_turn(request.session_id, request.choice)
    except NoPendingAmbiguousChoice as exc:
        raise HTTPException(
            status_code=404,
            detail=f"No pending choice for session_id={str(exc)!r}",
        ) from exc


@app.get("/sessions", response_model=list[SessionOut])
async def list_sessions() -> list[dict]:
    return chat_log.list_sessions()


@app.patch("/sessions/{session_id}", response_model=SessionOut)
async def rename_session(session_id: str, body: SessionRename) -> dict:
    renamed = chat_log.rename_session(session_id, body.title)
    if renamed is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return renamed


@app.get("/sessions/{session_id}/history", response_model=list[MessageOut])
async def get_session_history(session_id: str) -> list[dict]:
    return chat_log.get_history(session_id)


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    checkpointer = await get_checkpointer()
    await checkpointer.adelete_thread(session_id)
    chat_log.delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}
