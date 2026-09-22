import os

import pytest

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


@pytest.mark.live
@pytest.mark.skipif(not (GOOGLE_API_KEY and TAVILY_API_KEY), reason="requires real GOOGLE_API_KEY and TAVILY_API_KEY")
def test_full_pipeline_runs_live_end_to_end():
    """One real run: real Tavily search, real Gemini embeddings, real Gemini
    generation. No mocks. Required for Phase 2 sign-off (not a substitute
    for the mocked tier — this only proves the wiring works against the
    real APIs).
    """
    import asyncio
    import uuid

    from app.graph.pipeline import run
    from app.memory import chat_log

    session_id = chat_log.ensure_session(title="[live test]")
    try:
        prompt = "What are the main applications of quantum computing?"
        # gemini_only=True: this test's purpose is proving REAL Gemini generation
        # specifically (its whole docstring), not that a gateway fallback happened to work.
        result = asyncio.run(run(prompt, session_id=session_id, turn_id=uuid.uuid4().hex, gemini_only=True))
    finally:
        chat_log.delete_session(session_id)

    assert result["keywords"]
    assert result["raw_results"]
    assert result["filtered_results"]
    assert result["retrieved_chunks"]
    assert result["answer"]
    assert result["citations"]
    for citation in result["citations"]:
        assert citation.url.startswith("http")
