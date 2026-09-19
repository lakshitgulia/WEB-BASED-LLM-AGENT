import logging

import pytest

from app.memory.checkpointer import get_checkpointer
from app.schemas import Citation
from app.services.embedding_service import RetrievedChunk
from app.services.search_service import SearchResult


@pytest.mark.asyncio
async def test_custom_state_types_round_trip_without_unregistered_type_warning(caplog):
    saver = await get_checkpointer()
    serde = saver.serde

    payload = {
        "raw_results": [SearchResult(title="T", url="https://example.com", content="C")],
        "retrieved_chunks": [RetrievedChunk(text="x", url="https://example.com", title="T")],
        "citations": [Citation(index=1, url="https://example.com", title="T")],
    }

    with caplog.at_level(logging.WARNING):
        type_, data = serde.dumps_typed(payload)
        result = serde.loads_typed((type_, data))

    assert result == payload
    assert "unregistered type" not in caplog.text.lower()
