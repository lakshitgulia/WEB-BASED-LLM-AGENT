"""Real Docling parsing exercised against small, real PDF fixtures (DPR
§20.2) — Docling itself is never mocked here; only the quality-threshold
routing this module computes on top of a real extraction is under test.
"""

from app.config import get_settings
from app.services import docling_service
from tests.pdf_fixtures import make_blank_pdf, make_text_pdf

TEXT_LINES = [
    "The quick brown fox jumps over the lazy dog.",
    "Docling extraction quality tests rely on this real text layer.",
    "This paragraph exists purely to give the extractor something real to read.",
    "Repeated across enough lines that this page comfortably clears any sane per-page threshold.",
]


def test_extract_on_a_real_text_pdf_returns_the_actual_text_and_flags_quality_ok():
    pdf_bytes = make_text_pdf(TEXT_LINES, num_pages=2)

    result = docling_service.extract(pdf_bytes, "real_text.pdf")

    assert result.num_pages == 2
    assert "quick brown fox" in result.text
    assert "extraction quality tests" in result.text
    assert result.avg_chars_per_page > get_settings().MIN_CHARS_PER_PAGE_THRESHOLD
    assert result.quality_ok is True


def test_extract_on_a_real_blank_pdf_yields_near_zero_text_and_flags_quality_not_ok():
    pdf_bytes = make_blank_pdf(num_pages=2)

    result = docling_service.extract(pdf_bytes, "scanned_blank.pdf")

    assert result.num_pages == 2
    assert result.avg_chars_per_page < get_settings().MIN_CHARS_PER_PAGE_THRESHOLD
    assert result.quality_ok is False


def test_quality_ok_is_the_actual_threshold_comparison_not_a_hardcoded_true(mocker):
    """Mutation-style check on the threshold comparison itself: with the
    configured threshold raised above a real text page's own density, the
    same real extraction must now be flagged poor-quality. Proves
    quality_ok is actually computed from avg_chars_per_page vs the
    threshold, not a constant.
    """
    pdf_bytes = make_text_pdf(TEXT_LINES, num_pages=1)
    baseline = docling_service.extract(pdf_bytes, "real_text.pdf")
    assert baseline.quality_ok is True

    mocker.patch(
        "app.services.docling_service.get_settings",
        return_value=mocker.Mock(MIN_CHARS_PER_PAGE_THRESHOLD=10**9),
    )

    result = docling_service.extract(pdf_bytes, "real_text.pdf")
    assert result.quality_ok is False
    # The extracted text and page count are unaffected by the threshold —
    # only the quality verdict flips.
    assert result.text == baseline.text
    assert result.num_pages == baseline.num_pages
