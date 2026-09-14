import asyncio
import uuid

from langchain_core.embeddings import DeterministicFakeEmbedding

from app.schemas import AnswerWithCitations, Citation
from app.services.search_service import SearchResult

QUERY = "What are the main applications of quantum computing?"

# 3 genuinely relevant results + 7 unrelated ones, verified against the real
# YAKE + BM25 pipeline (no mocking of keyword extraction or ranking) to
# confirm exactly the 3 relevant ones survive at the default threshold.
RAW_RESULTS = [
    SearchResult(
        title="Quantum Computing Applications in Cryptography",
        url="https://example.com/quantum-crypto",
        content=(
            "Quantum computing applications in cryptography allow breaking classical "
            "encryption schemes using quantum algorithms like Shor's algorithm for "
            "factoring large numbers."
        ),
    ),
    SearchResult(
        title="Quantum Computing in Drug Discovery",
        url="https://example.com/quantum-drugs",
        content=(
            "One of the most promising quantum computing applications is drug "
            "discovery, where quantum computers simulate molecular interactions far "
            "faster than classical computers."
        ),
    ),
    SearchResult(
        title="Quantum Computing for Optimization Problems",
        url="https://example.com/quantum-optimization",
        content=(
            "Quantum computing applications extend to optimization problems in "
            "logistics and finance, using quantum annealing to find near-optimal "
            "solutions quickly."
        ),
    ),
    SearchResult(
        title="Best Pasta Recipes for Weeknight Dinners",
        url="https://example.com/pasta",
        content="These pasta recipes are quick, easy, and perfect for a weeknight dinner with simple ingredients.",
    ),
    SearchResult(
        title="Top Celebrity Fashion Trends This Season",
        url="https://example.com/fashion",
        content="Celebrity fashion trends this season include oversized blazers, vintage denim, and bold accessories.",
    ),
    SearchResult(
        title="Local Football Team Wins Championship",
        url="https://example.com/football",
        content="The local football team celebrated a thrilling championship win after a dramatic overtime victory.",
    ),
    SearchResult(
        title="Gardening Tips for Spring",
        url="https://example.com/gardening",
        content="Spring gardening tips include preparing soil, planting seedlings, and protecting young plants.",
    ),
    SearchResult(
        title="History of Ancient Rome",
        url="https://example.com/rome",
        content="Ancient Rome's history spans centuries of political change, military conquest, and cultural achievements.",
    ),
    SearchResult(
        title="Yoga Poses for Beginners",
        url="https://example.com/yoga",
        content="Beginner yoga poses focus on flexibility and breathing, including downward dog and child's pose.",
    ),
    SearchResult(
        title="Best Hiking Trails in the Pacific Northwest",
        url="https://example.com/hiking",
        content="The Pacific Northwest offers stunning hiking trails through old-growth forests and waterfalls.",
    ),
]

IRRELEVANT_TELLS = ["pasta", "celebrity", "football", "gardening", "rome", "yoga", "hiking", "baguette"]


class SpyEmbeddings:
    """Wraps a real (fake) embeddings object and records every text it's asked to embed."""

    def __init__(self, inner):
        self._inner = inner
        self.embedded_texts: list[str] = []

    def embed_documents(self, texts):
        self.embedded_texts.extend(texts)
        return self._inner.embed_documents(texts)

    def embed_query(self, text):
        return self._inner.embed_query(text)


class FakeStructuredLLM:
    """Always cites index 1 with a deliberately WRONG url/title, so the test
    can prove citation_assembly reconciles against the real retrieved chunk
    rather than trusting whatever the model echoed back.
    """

    def invoke(self, prompt):
        return AnswerWithCitations(
            answer="Quantum computing has several applications [1].",
            citations=[Citation(index=1, url="https://hallucinated.example/wrong", title="Hallucinated title")],
        )


def test_pipeline_drops_irrelevant_results_before_embedding_and_maps_citations_to_real_chunks(mocker):
    spy = SpyEmbeddings(DeterministicFakeEmbedding(size=32))

    mocker.patch("app.services.search_service.search", return_value=RAW_RESULTS)
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=spy)
    mocker.patch("app.services.llm_service._build_llm", return_value=FakeStructuredLLM())
    mocker.patch("app.memory.chat_log.append_message")  # chat_log has its own round-trip tests

    from app.graph.pipeline import build_graph

    # build_graph() with no explicit checkpointer falls back to the process-
    # singleton get_checkpointer() (shared across the whole test session), so
    # a unique thread_id avoids leaking state into/from unrelated tests.
    thread_id = f"test-thread-{uuid.uuid4().hex}"
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = asyncio.run(
        graph.ainvoke({"prompt": QUERY, "session_id": thread_id, "turn_id": "turn-1"}, config=config)
    )

    # --- ranking actually happened ---
    filtered_urls = {r.url for r in result["filtered_results"]}
    assert filtered_urls == {
        "https://example.com/quantum-crypto",
        "https://example.com/quantum-drugs",
        "https://example.com/quantum-optimization",
    }

    # --- (a) irrelevant content never reached the embedding call ---
    assert spy.embedded_texts, "expected at least one chunk to have been embedded"
    embedded_blob = " ".join(spy.embedded_texts).lower()
    for tell in IRRELEVANT_TELLS:
        assert tell not in embedded_blob, f"irrelevant content leaked into embedding call: {tell!r}"
    assert "quantum" in embedded_blob

    # --- (b) citations map back to the ACTUAL retrieved chunk, not the model's echo ---
    retrieved = result["retrieved_chunks"]
    assert retrieved, "expected at least one retrieved chunk"
    citations = result["citations"]
    assert len(citations) == 1
    assert citations[0].url == retrieved[0].url
    assert citations[0].title == retrieved[0].title
    assert citations[0].url != "https://hallucinated.example/wrong"
