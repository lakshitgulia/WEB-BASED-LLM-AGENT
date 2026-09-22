"""Hand-rolled minimal, valid PDF builders for Phase 9 Workstream A tests
(no external PDF-writing dependency in requirements.txt) — a real text-
bearing PDF and a real PDF with pages that carry no text layer at all
(stands in for a scanned/image-only document), both real enough for actual
Docling parsing, not mocks of Docling itself.
"""

import io


def make_text_pdf(lines: list[str], num_pages: int = 1) -> bytes:
    """A real, valid multi-page PDF whose pages actually contain the given
    text lines as a proper PDF content stream (Tj text-show operators) —
    Docling extracts this like any normal text-based PDF.
    """
    font_obj_num = 3
    content_obj_start = 4
    page_obj_start = content_obj_start + num_pages

    body_objs: dict[int, bytes] = {}
    body_objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{page_obj_start + i} 0 R" for i in range(num_pages))
    body_objs[2] = f"<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>".encode()
    body_objs[font_obj_num] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    for i in range(num_pages):
        text_ops = []
        y = 750
        for line in lines:
            text_ops.append(f"BT /F1 12 Tf 72 {y} Td ({line} page {i + 1}) Tj ET")
            y -= 18
        stream = "\n".join(text_ops).encode()
        body_objs[content_obj_start + i] = f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"

    for i in range(num_pages):
        body_objs[page_obj_start + i] = (
            f"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 {font_obj_num} 0 R >> >> "
            f"/MediaBox [0 0 612 792] /Contents {content_obj_start + i} 0 R >>"
        ).encode()

    return _assemble_pdf(body_objs)


def make_blank_pdf(num_pages: int = 1) -> bytes:
    """A real, valid PDF whose pages have NO content stream at all — zero
    extractable text, standing in for a scanned/image-only document without
    needing real image assets or OCR.
    """
    page_obj_start = 3
    body_objs: dict[int, bytes] = {}
    body_objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{page_obj_start + i} 0 R" for i in range(num_pages))
    body_objs[2] = f"<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>".encode()
    for i in range(num_pages):
        body_objs[page_obj_start + i] = b"<< /Type /Page /Parent 2 0 R /Resources << >> /MediaBox [0 0 612 792] >>"

    return _assemble_pdf(body_objs)


def _assemble_pdf(body_objs: dict[int, bytes]) -> bytes:
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for num in sorted(body_objs):
        offsets[num] = buf.tell()
        buf.write(f"{num} 0 obj\n".encode())
        buf.write(body_objs[num])
        buf.write(b"\nendobj\n")

    xref_start = buf.tell()
    max_num = max(body_objs) + 1
    buf.write(f"xref\n0 {max_num}\n".encode())
    buf.write(b"0000000000 65535 f \n")
    for num in range(1, max_num):
        buf.write(f"{offsets.get(num, 0):010d} 00000 n \n".encode())
    buf.write(f"trailer\n<< /Size {max_num} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF".encode())
    return buf.getvalue()
