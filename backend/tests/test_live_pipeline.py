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

    from app.graph.pipeline import build_graph

    graph = build_graph()
    prompt = "What are the main applications of quantum computing?"
    result = asyncio.run(graph.ainvoke({"prompt": prompt}))

    assert result["keywords"]
    assert result["raw_results"]
    assert result["filtered_results"]
    assert result["retrieved_chunks"]
    assert result["answer"]
    assert result["citations"]
    for citation in result["citations"]:
        assert citation.url.startswith("http")
