"""POST /chat/attachment (DPR §10, Phase 9 Workstream A) — a new, additive
endpoint. The graph run itself is mocked the same way test_chat_endpoint.py
mocks /chat (via app.core.concurrency.run), so these tests focus on: the
multipart upload actually reaching the graph as an AttachmentInput, the
empty-message no-prompt case being accepted, and ingested_via showing up in
the response. Existing /chat, /chat/stream, /chat/batch tests run
unmodified in the same suite to prove they're unaffected.
"""

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import Citation
from app.services.search_service import SearchResult
from tests.pdf_fixtures import make_text_pdf

client = TestClient(app)

SMALL_PDF = make_text_pdf(["A small real text PDF for the attachment endpoint."], num_pages=1)


def test_chat_attachment_with_a_message_returns_ingested_via_and_threads_the_file_through(mocker):
    mocker.patch("app.memory.chat_log.ensure_session", return_value="new-session-id")
    run_mock = mocker.patch(
        "app.core.concurrency.run",
        return_value={
            "answer": "The document discusses quantum computing [1].",
            "citations": [Citation(index=1, url="https://example.com", title="Example")],
            "ranked_results": [SearchResult(title="Example", url="https://example.com", content="...")],
            "ingested_via": "docling",
        },
    )

    response = client.post(
        "/chat/attachment",
        data={"message": "What does this document say?"},
        files={"file": ("report.pdf", SMALL_PDF, "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ingested_via"] == "docling"
    assert body["answer"] == "The document discusses quantum computing [1]."
    assert body["session_id"] == "new-session-id"

    run_mock.assert_called_once()
    kwargs = run_mock.call_args.kwargs
    assert kwargs["attachment"]["filename"] == "report.pdf"
    assert kwargs["attachment"]["content_type"] == "application/pdf"
    assert kwargs["attachment"]["data"] == SMALL_PDF


def test_chat_attachment_with_no_message_is_accepted_as_the_no_prompt_flow(mocker):
    mocker.patch("app.memory.chat_log.ensure_session", return_value="new-session-id")
    run_mock = mocker.patch(
        "app.core.concurrency.run",
        return_value={
            "answer": "",
            "citations": [],
            "ranked_results": [],
            "ingested_via": "docling",
        },
    )

    response = client.post(
        "/chat/attachment",
        data={},  # no "message" field at all
        files={"file": ("report.pdf", SMALL_PDF, "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json()["ingested_via"] == "docling"
    assert run_mock.call_args.args[0] == ""  # prompt threaded through as empty string


def test_chat_attachment_reports_colpali_vision_ingestion_when_that_path_was_used(mocker):
    mocker.patch("app.memory.chat_log.ensure_session", return_value="new-session-id")
    mocker.patch(
        "app.core.concurrency.run",
        return_value={
            "answer": "Described from the scanned page image.",
            "citations": [],
            "ranked_results": [],
            "ingested_via": "colpali_vision",
        },
    )

    response = client.post(
        "/chat/attachment",
        data={"message": "Summarize this scan."},
        files={"file": ("scan.pdf", SMALL_PDF, "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json()["ingested_via"] == "colpali_vision"


def test_chat_attachment_requires_a_file():
    response = client.post("/chat/attachment", data={"message": "hello"})
    assert response.status_code == 422


def test_existing_chat_endpoint_response_has_no_ingested_via_field_set_by_default(mocker):
    """Regression: /chat never touches an attachment, so its response's new
    (backward-compatible) ingested_via field must stay None.
    """
    mocker.patch("app.memory.chat_log.ensure_session", return_value="new-session-id")
    mocker.patch(
        "app.core.concurrency.run",
        return_value={
            "answer": "Paris is the capital of France [1].",
            "citations": [Citation(index=1, url="https://geo.example", title="Geo")],
            "ranked_results": [SearchResult(title="Geo", url="https://geo.example", content="...")],
        },
    )

    response = client.post("/chat", json={"message": "What is the capital of France?"})

    assert response.status_code == 200
    assert response.json()["ingested_via"] is None
