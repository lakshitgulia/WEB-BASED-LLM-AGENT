from fastapi import FastAPI

from app.core.concurrency import run_batch, run_chat_turn
from app.memory import chat_log
from app.memory.checkpointer import get_checkpointer
from app.schemas import ChatBatchRequest, ChatRequest, ChatResponse, MessageOut

app = FastAPI(title="Web-Grounded RAG Assistant")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    return await run_chat_turn(request)


@app.post("/chat/batch", response_model=list[ChatResponse])
async def chat_batch(batch: ChatBatchRequest) -> list[ChatResponse]:
    return await run_batch(batch.requests)


@app.get("/sessions/{session_id}/history", response_model=list[MessageOut])
async def get_session_history(session_id: str) -> list[dict]:
    return chat_log.get_history(session_id)


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    get_checkpointer().delete_thread(session_id)
    chat_log.delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}
