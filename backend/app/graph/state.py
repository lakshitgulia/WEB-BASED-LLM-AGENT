from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.schemas import Citation
from app.services.embedding_service import RetrievedChunk
from app.services.search_service import SearchResult


class GraphState(TypedDict, total=False):
    session_id: str
    turn_id: str
    prompt: str
    # Phase 8: True only for the eval harness (backend/eval/run_eval.py) —
    # keeps generation/contextualization Gemini-only (bypassing the gateway's
    # Groq/OpenRouter/HF fallback) so a scored run never silently mixes in a
    # different model's answer. False (default) for real traffic, which goes
    # through app/llm_gateway/dispatch.py normally. See app/graph/nodes.py.
    gemini_only: bool
    chat_history: Annotated[list[BaseMessage], add_messages]
    standalone_query: str
    keywords: list[str]
    raw_results: list[SearchResult]
    ranked_results: list[SearchResult]  # full top-10, ranked, nothing dropped — DPR §9 "sources consulted"
    filtered_results: list[SearchResult]
    chunks: list[RetrievedChunk]
    retrieved_chunks: list[RetrievedChunk]
    answer: str
    citations: list[Citation]
