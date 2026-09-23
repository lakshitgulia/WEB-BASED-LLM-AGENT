import uuid

from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.main import app
from app.schemas import AnswerWithCitations, Citation
from app.services.search_service import SearchResult

client = TestClient(app)

# Three deliberately unrelated topics — if isolation ever breaks and one
# session's chunks leak into another's generation prompt, the answer or
# citation for that session would visibly belong to the WRONG topic.
TOPICS = [
    {
        "prompt": "What are the main applications of quantum computing?",
        "raw_results": [
            SearchResult(
                title="Quantum Computing Uses",
                url="https://example.com/quantum",
                content="Quantum computing applications include cryptography and simulation for quantum computing today.",
            )
        ],
        "answer": "Quantum computing is used in cryptography and simulation [1].",
    },
    {
        "prompt": "What defined Renaissance art?",
        "raw_results": [
            SearchResult(
                title="Renaissance Art Movement",
                url="https://example.com/renaissance",
                content="Renaissance art emphasized perspective, humanism, and realism in renaissance paintings.",
            )
        ],
        "answer": "Renaissance art emphasized perspective and humanism [1].",
    },
    {
        "prompt": "What do marine biologists study?",
        "raw_results": [
            SearchResult(
                title="Marine Biology Overview",
                url="https://example.com/marine",
                content="Marine biology studies ocean ecosystems, coral reefs, and marine biology species.",
            )
        ],
        "answer": "Marine biologists study ocean ecosystems and marine species [1].",
    },
]


def _fake_search(query, tool=None, redis_client=None):
    for topic in TOPICS:
        if topic["prompt"] == query:
            return topic["raw_results"]
    raise AssertionError(f"unexpected query reached search(): {query!r}")


class TopicAwareFakeLLM:
    """Returns the answer for whichever topic's source excerpt is actually
    IN the prompt it's asked to respond to. If cross-session isolation
    ever breaks and one session's retrieved chunks leak into another
    session's generation prompt, this either answers with the wrong
    topic (caught by the assertions below) or matches zero/multiple
    topics (caught by the assertion here).
    """

    def invoke(self, prompt):
        matches = [topic for topic in TOPICS if topic["raw_results"][0].url in prompt]
        assert len(matches) == 1, f"expected exactly one topic's content in the prompt, got {len(matches)}:\n{prompt}"
        topic = matches[0]
        return AnswerWithCitations(
            answer=topic["answer"],
            citations=[Citation(index=1, url=topic["raw_results"][0].url, title=topic["raw_results"][0].title)],
        )


def test_batch_runs_different_sessions_concurrently_with_no_cross_contamination(mocker):
    mocker.patch(
        "app.memory.chat_log.ensure_session",
        side_effect=lambda session_id=None, **kwargs: session_id or f"session-{uuid.uuid4().hex}",
    )
    mocker.patch("app.memory.chat_log.append_message")
    mocker.patch("app.services.search_service.search", side_effect=_fake_search)
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=DeterministicFakeEmbedding(size=32))
    # /chat/batch runs the real, default (gateway-enabled) node path — see
    # app/llm_gateway/dispatch.py — so the fake belongs at that seam, not
    # the old Gemini-only llm_client.build_structured_llm.
    topic_llm = TopicAwareFakeLLM()
    mocker.patch("app.llm_gateway.dispatch.generate_structured", side_effect=lambda prompt, schema, router=None: topic_llm.invoke(prompt))

    response = client.post("/chat/batch", json={"requests": [{"message": topic["prompt"]} for topic in TOPICS]})

    assert response.status_code == 200
    results = response.json()
    assert len(results) == len(TOPICS)

    # Order must match submission order (asyncio.gather's own guarantee),
    # and each result must match ITS OWN topic exactly — not a neighbor's,
    # and not a mix of two.
    session_ids = set()
    for topic, result in zip(TOPICS, results):
        assert result["answer"] == topic["answer"]
        assert result["citations"] == [
            {"index": 1, "url": topic["raw_results"][0].url, "title": topic["raw_results"][0].title, "snippet": None}
        ]
        session_ids.add(result["session_id"])

    assert len(session_ids) == len(TOPICS), "expected a distinct session_id per batch request"


def test_batch_continues_existing_sessions_when_session_ids_are_supplied(mocker):
    mocker.patch(
        "app.memory.chat_log.ensure_session",
        side_effect=lambda session_id=None, **kwargs: session_id or f"session-{uuid.uuid4().hex}",
    )
    mocker.patch("app.memory.chat_log.append_message")
    mocker.patch("app.services.search_service.search", side_effect=_fake_search)
    mocker.patch("app.services.embedding_service._build_embeddings", return_value=DeterministicFakeEmbedding(size=32))
    mocker.patch("app.services.llm_client.build_structured_llm", return_value=TopicAwareFakeLLM())

    response = client.post(
        "/chat/batch",
        json={
            "requests": [
                {"message": TOPICS[0]["prompt"], "session_id": "fixed-session-a"},
                {"message": TOPICS[1]["prompt"], "session_id": "fixed-session-b"},
            ]
        },
    )

    results = response.json()
    assert results[0]["session_id"] == "fixed-session-a"
    assert results[1]["session_id"] == "fixed-session-b"


def test_batch_bounds_concurrency_with_a_semaphore(mocker):
    """The batch respects BATCH_CONCURRENCY_LIMIT rather than firing every
    request at once — proven by observing the max number of in-flight
    calls never exceeds the configured limit.
    """
    import asyncio

    from app.core.concurrency import run_batch
    from app.schemas import ChatRequest

    in_flight = {"current": 0, "max_seen": 0}

    async def fake_run(prompt, session_id, turn_id):
        in_flight["current"] += 1
        in_flight["max_seen"] = max(in_flight["max_seen"], in_flight["current"])
        await asyncio.sleep(0.01)
        in_flight["current"] -= 1
        return {"answer": f"answer for {prompt}", "citations": [], "ranked_results": []}

    mocker.patch("app.core.concurrency.run", side_effect=fake_run)
    mocker.patch(
        "app.core.concurrency.chat_log.ensure_session",
        side_effect=lambda session_id=None, **kwargs: session_id or f"session-{uuid.uuid4().hex}",
    )

    requests = [ChatRequest(message=f"prompt {i}") for i in range(10)]
    results = asyncio.run(run_batch(requests, concurrency_limit=3))

    assert len(results) == 10
    assert in_flight["max_seen"] <= 3
