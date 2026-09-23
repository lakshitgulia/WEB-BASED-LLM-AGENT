"""docling_extract_node (DPR §20.2/§20.4, Phase 9 Workstream A). Real
Docling extraction against real small PDF fixtures; colpali_service is
mocked since Workstream B's implementation isn't ready yet (both its
success path and both ColPaliUnavailable reasons must be covered, per the
brief — this is the most scrutinized behavior in this phase).
"""

from app.graph.nodes import docling_extract_node
from app.services.colpali_service import ColPaliUnavailable
from tests.pdf_fixtures import make_blank_pdf, make_text_pdf

GOOD_TEXT_LINES = [
    "The quick brown fox jumps over the lazy dog.",
    "Docling extraction quality tests rely on this real text layer.",
    "This paragraph exists purely to give the extractor something real to read.",
    "Repeated across enough lines that this page comfortably clears any sane per-page threshold.",
]


def _attachment(pdf_bytes: bytes, filename: str = "upload.pdf") -> dict:
    return {"filename": filename, "content_type": "application/pdf", "data": pdf_bytes}


def test_good_quality_docling_extraction_is_used_directly_and_colpali_is_never_called(mocker):
    colpali_spy = mocker.patch("app.graph.nodes.colpali_service.describe_scanned_document")

    state = {"attachment": _attachment(make_text_pdf(GOOD_TEXT_LINES, num_pages=1))}
    result = docling_extract_node(state)

    assert result["extraction_method"] == "docling"
    assert "quick brown fox" in result["extracted_content"]
    assert result["extraction_notice"] is None
    colpali_spy.assert_not_called()


def test_poor_quality_docling_extraction_falls_back_to_colpali_success(mocker):
    colpali_spy = mocker.patch(
        "app.graph.nodes.colpali_service.describe_scanned_document",
        return_value="A vision-model description of the scanned page.",
    )

    state = {"attachment": _attachment(make_blank_pdf(num_pages=1))}
    result = docling_extract_node(state)

    assert result["extraction_method"] == "colpali_vision"
    assert result["extracted_content"] == "A vision-model description of the scanned page."
    assert result["extraction_notice"] is None
    colpali_spy.assert_called_once()
    call_args = colpali_spy.call_args.args
    assert call_args[1] == "upload.pdf"


def test_poor_quality_extraction_with_colpali_unavailable_non_mac_degrades_to_docling_text_with_distinct_notice(mocker):
    mocker.patch(
        "app.graph.nodes.colpali_service.describe_scanned_document",
        side_effect=ColPaliUnavailable(reason="non_mac", message="not a mac"),
    )

    state = {"attachment": _attachment(make_blank_pdf(num_pages=1))}
    result = docling_extract_node(state)

    assert result["extraction_method"] == "docling"
    assert result["extracted_content"] == ""  # blank PDF's own (poor) docling text, used anyway
    assert result["extraction_notice"] is not None
    assert "Mac-only feature" in result["extraction_notice"]
    assert "not available in this environment" in result["extraction_notice"]


def test_poor_quality_extraction_with_colpali_unavailable_service_not_running_degrades_with_distinct_notice(mocker):
    mocker.patch(
        "app.graph.nodes.colpali_service.describe_scanned_document",
        side_effect=ColPaliUnavailable(reason="service_not_running", message="service down"),
    )

    state = {"attachment": _attachment(make_blank_pdf(num_pages=1))}
    result = docling_extract_node(state)

    assert result["extraction_method"] == "docling"
    assert result["extracted_content"] == ""
    assert result["extraction_notice"] is not None
    assert "start it" in result["extraction_notice"]
    assert "local ColPali service" in result["extraction_notice"]


def test_the_two_colpali_unavailable_notices_are_genuinely_different_strings(mocker):
    """The single most scrutinized behavior in this phase (DPR §18): never
    a generic/shared error message for the two different failure reasons.
    """
    notices = {}
    for reason in ("non_mac", "service_not_running"):
        mocker.patch(
            "app.graph.nodes.colpali_service.describe_scanned_document",
            side_effect=ColPaliUnavailable(reason=reason, message="x"),
        )
        state = {"attachment": _attachment(make_blank_pdf(num_pages=1))}
        notices[reason] = docling_extract_node(state)["extraction_notice"]

    assert notices["non_mac"] != notices["service_not_running"]
    # Neither notice is a bare/generic error string.
    for notice in notices.values():
        assert len(notice) > 40
