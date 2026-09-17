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
