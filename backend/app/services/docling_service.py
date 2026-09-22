"""Docling text extraction (DPR §20.1-20.3, Phase 9 Workstream A).

Wraps the `docling` package to pull plain text out of an uploaded file's
bytes, and computes the quality signal (`avg_chars_per_page`, per DPR
§20.2's pseudocode) that app/graph/nodes.py::docling_extract_node uses to
decide between using this text directly or falling back to the ColPali
vision path (app/services/colpali_service.py).

OCR is deliberately left off (`do_ocr=False`): this module extracts
whatever text layer the document already has, on CPU, in a fraction of a
second per page (DPR §20.3). Recovering a document that lacks a real text
layer is ColPali's job, not Docling's built-in OCR engine's — running
Docling's own OCR here would blur the quality signal this module exists to
produce and reintroduce exactly the model-download/latency cost DPR
§20.4's local-MPS design is trying to keep off this path.
"""

from dataclasses import dataclass
from io import BytesIO

from app.config import get_settings


@dataclass(frozen=True)
class DoclingExtractionResult:
    text: str
    num_pages: int
    avg_chars_per_page: float
    # Whether `text` clears MIN_CHARS_PER_PAGE_THRESHOLD (DPR §20.2). Callers
    # that want the raw ratio instead of this project's threshold decision
    # can still use avg_chars_per_page directly.
    quality_ok: bool


_converter = None


def _get_converter():
    """Built lazily (not at import time) so importing this module never
    pays docling's model-loading cost, and so tests that never call
    `extract` never need docling's layout-model weights on disk. Cached as
    a process-wide singleton after that, since constructing it reloads
    Docling's layout-model weights — not something a caller extracting
    several attachments (or a test suite with several extraction tests)
    should pay repeatedly.
    """
    global _converter
    if _converter is None:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        _converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)})
    return _converter


def extract(file_bytes: bytes, filename: str) -> DoclingExtractionResult:
    """Run Docling on an uploaded file's raw bytes and score the result's
    extraction quality (DPR §20.2: avg_chars_per_page vs
    MIN_CHARS_PER_PAGE_THRESHOLD).
    """
    from docling_core.types.io import DocumentStream

    converter = _get_converter()
    stream = DocumentStream(name=filename, stream=BytesIO(file_bytes))
    result = converter.convert(stream)

    document = result.document
    text = document.export_to_text()
    num_pages = document.num_pages() or 1
    avg_chars_per_page = len(text) / max(num_pages, 1)

    settings = get_settings()
    quality_ok = avg_chars_per_page > settings.MIN_CHARS_PER_PAGE_THRESHOLD

    return DoclingExtractionResult(
        text=text,
        num_pages=num_pages,
        avg_chars_per_page=avg_chars_per_page,
        quality_ok=quality_ok,
    )
