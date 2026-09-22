"""Standalone host-side ColPali retrieval service (DPR §20.4/§21.2, v12).

Apple Silicon macOS only. Runs OUTSIDE Docker, as its own process, in its
own venv (see README.md) -- never part of `docker-compose up`, never
present in any deployed/hosted environment. This is the exact framing DPR
§6 already uses for the Ollama fallback: a documented, manual,
developer-machine-only second step, checked for at runtime by the caller
rather than assumed to exist.

Scope -- retrieval only (DPR §20.5): given a document's raw bytes, this
service identifies and returns the page image(s) worth looking at more
closely. It never calls a vision LLM and never needs an OpenRouter key --
that happens one layer up, in the Dockerized backend's
app/services/colpali_service.py, which already has API-key access via this
project's existing config.

Response shape (the client-side contract -- see backend's
colpali_service.py, which depends on this exactly):

    GET /health
        200 {"status": "ok", "mps_available": bool}
        Never loads the model. A fast reachability check only, so the
        backend can distinguish "service not running" from "service
        running but slow" without paying for a full document round trip
        (see colpali_service.py's short-timeout reachability check).

    POST /retrieve  (multipart/form-data, field name "file")
        200 {
            "filename": str,
            "num_pages": int,          # total pages in the source document
            "pages": [
                {"page_number": int, "image_base64": str}   # PNG bytes, base64-encoded, no data: URI prefix
            ],
        }
        The "pages" list is the subset of pages this service judged most
        worth describing (see _select_relevant_pages below for the
        selection rule and why it exists), capped at MAX_RETURNED_PAGES.

Design note on "relevant" page selection: DPR §20.2's own
`colpali_retrieve(file_bytes)` pseudocode takes no query -- this fallback
runs during ingestion, before any query-conditioned retrieval step exists
downstream (the vision model's text description is what later feeds
keyword extraction / intent_classify, not the other way around). With no
query to score pages against, "relevant" here means "visually
information-dense" -- this service uses ColPali's own patch-embedding
model as a cheap content-density signal (mean patch-embedding L2 norm per
page) rather than inventing a separate heuristic, and returns the
highest-scoring pages up to the cap. This is a documented interpretation
Workstream B made, not something DPR §20 pins down explicitly.
"""

import base64
import io
import logging
import platform
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

logger = logging.getLogger("colpali_host")

# Fixed local port -- see README.md for why this one (checked against
# backend/.env.example and docker-compose.yml's ports first: 8000 is the
# backend, 8080 the frontend, 6379 Redis; 8077 is free).
PORT = 8077

# Cap on how many page images this service ever returns from one document,
# regardless of how many pages the source has -- keeps the downstream
# vision-model call (one OpenRouter request per returned page, done by
# colpali_service.py) bounded and cheap even for a long scanned PDF.
MAX_RETURNED_PAGES = 4

# Model checkpoint. ColQwen2 is colpali-engine's more actively maintained
# late-interaction checkpoint family as of 0.3.18; ColPali's own v1.x
# checkpoints work identically through the same base API if swapped later.
MODEL_NAME = "vidore/colqwen2-v1.0"

app = FastAPI(title="ColPali host-side retrieval service")


class HealthResponse(BaseModel):
    status: str
    mps_available: bool


class PageImage(BaseModel):
    page_number: int
    image_base64: str


class RetrieveResponse(BaseModel):
    filename: str
    num_pages: int
    pages: list[PageImage]


def _is_apple_silicon_mac() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


@lru_cache
def _get_model_and_processor():
    """Lazily loads the ColPali/ColQwen model + processor on first use, not
    at import/startup time -- so `GET /health` (and simply starting this
    process) never pays for a multi-GB model download/load. Cached after
    the first call so repeat requests reuse the loaded model.
    """
    import torch
    from colpali_engine.models import ColQwen2, ColQwen2Processor

    if not _is_apple_silicon_mac():
        # This module only ever runs on a developer's Apple Silicon Mac
        # (README.md) -- if it's somehow started elsewhere, fail loudly at
        # model-load time rather than silently running on CPU.
        raise RuntimeError("colpali_host must run on an Apple Silicon Mac (MPS required).")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device != "mps":
        logger.warning("MPS not available at model-load time; falling back to CPU (will be slow).")

    model = ColQwen2.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16).to(device).eval()
    processor = ColQwen2Processor.from_pretrained(MODEL_NAME)
    return model, processor, device


def _rasterize_pages(file_bytes: bytes, filename: str) -> list:
    """Returns a list of PIL Images, one per page. PDFs are rasterized with
    pypdfium2; anything else (a plain image attachment routed through this
    same fallback) is treated as a single-page "document".
    """
    from PIL import Image

    if filename.lower().endswith(".pdf"):
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(file_bytes)
        try:
            return [page.render(scale=2.0).to_pil() for page in pdf]
        finally:
            pdf.close()

    return [Image.open(io.BytesIO(file_bytes)).convert("RGB")]


def _select_relevant_pages(images: list) -> list[int]:
    """Returns the indices (0-based) of the highest content-density pages,
    most-relevant-first, capped at MAX_RETURNED_PAGES. See the module
    docstring's design note for why L2 norm of patch embeddings is used as
    the density signal when there is no query to score against.

    The model is only loaded here, inside the `len(images) >
    MAX_RETURNED_PAGES` branch -- a document that already fits under the
    cap needs no scoring at all, so a short document never pays for a
    model load (multi-GB weights, real download time) it doesn't need.
    This is also what keeps `GET /health` and small-document `/retrieve`
    calls fast in practice, not just in principle.
    """
    if len(images) <= MAX_RETURNED_PAGES:
        return list(range(len(images)))

    import torch

    model, processor, device = _get_model_and_processor()
    scores = []
    with torch.no_grad():
        for idx, image in enumerate(images):
            batch = processor.process_images([image]).to(device)
            embedding = model(**batch)  # (1, num_patches, dim)
            scores.append((idx, embedding.float().norm(dim=-1).mean().item()))

    scores.sort(key=lambda pair: pair[1], reverse=True)
    top_indices = [idx for idx, _ in scores[:MAX_RETURNED_PAGES]]
    return sorted(top_indices)  # keep original page order in the response


def _encode_png(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Never loads the model -- see the module docstring. Reports MPS
    availability as a cheap diagnostic, but does not gate on it: a Mac
    without MPS actually available would fail loudly at model-load time on
    the first real /retrieve call instead, which is the more useful place
    to surface that specific problem.
    """
    try:
        import torch

        mps_available = bool(torch.backends.mps.is_available())
    except ImportError:
        mps_available = False
    return HealthResponse(status="ok", mps_available=mps_available)


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(file: UploadFile = File(...)) -> RetrieveResponse:
    file_bytes = await file.read()
    filename = file.filename or "upload"

    try:
        images = _rasterize_pages(file_bytes, filename)
    except Exception as exc:  # noqa: BLE001 -- surfaced to the caller as a 422, not a bare 500
        raise HTTPException(status_code=422, detail=f"Could not read '{filename}' as a document: {exc}") from exc

    if not images:
        raise HTTPException(status_code=422, detail=f"'{filename}' contains no pages to retrieve.")

    selected = _select_relevant_pages(images)

    return RetrieveResponse(
        filename=filename,
        num_pages=len(images),
        pages=[PageImage(page_number=i + 1, image_base64=_encode_png(images[i])) for i in selected],
    )


def _run() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)


if __name__ == "__main__":
    _run()
