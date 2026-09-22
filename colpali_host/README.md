# ColPali host-side retrieval service (developer-machine-only)

Standalone visual-retrieval sidecar for scanned/image-heavy document
support (DPR §20.4/§20.5, "resolved v12"; §7 "Visual retrieval" row).
Mirrors the framing DPR §6 already uses for the local Ollama fallback: this
is a **documented, manual, developer-machine-only second step**, never
started by `docker-compose up`, never present in any deployed/hosted
environment, and checked for at runtime by the caller (the Dockerized
backend's `app/services/colpali_service.py`) rather than assumed to exist.

## Why this exists, and why it's not inside Docker

ColPali/ColQwen needs Apple's Metal (MPS) backend to run at a usable speed
on a developer Mac. MPS is Apple-only and does not exist on Linux at any
`torch` version — so it can never run inside the Linux container
`docker-compose` builds for the backend, regardless of version pinning
(DPR §20.4). The only way to get real MPS acceleration is a process running
natively on the host, outside Docker. That's this directory: its own venv,
its own dependencies, called over plain HTTP by the Dockerized backend
(`http://host.docker.internal:8077` from inside a container, or
`http://localhost:8077` when the backend itself is also run outside Docker
during local dev).

**Requirements: macOS + Apple Silicon only.** There is no fallback mode —
if the host isn't a qualifying Mac, don't run this service; the backend
detects that case itself (`ColPaliUnavailable(reason="non_mac")`) without
ever trying to reach it.

## Setup

```bash
cd colpali_host
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.13.0` — inside `colpali-engine==0.3.18`'s
required range (`torch>=2.2.0,<2.14.0`) and live-verified on Apple Silicon
this session:

```
torch: 2.13.0 mps built: True mps available: True
real mps op: tensor([3., 3., 3., 3.], device='mps:0')
```

If you ever change the `torch` pin, re-run that same check
(`python -c "import torch; print(torch.backends.mps.is_available())"` plus
a real tensor op on `device='mps'`) before trusting it — `mps built: True`
alone does not mean a real op will succeed, and colpali-engine has a real
upper bound on the `torch` versions it supports.

## Running it

```bash
source venv/bin/activate
python main.py
```

Runs on **port 8077**, fixed. Chosen by checking every port already in use
elsewhere in this project first: `8000` is the backend, `8080` the
frontend, `6379` Redis (`docker-compose.yml`) — `8077` was free.

This is a plain `uvicorn.run(...)` call inside `main.py`, not a
`docker-compose` service — start it manually, in its own terminal, whenever
you want scanned-document support to actually work locally. Forgetting to
start it is not an error on the backend's side: `describe_scanned_document`
in `backend/app/services/colpali_service.py` does a fast health-check
first and raises a distinguishable, user-facing error
(`ColPaliUnavailable(reason="service_not_running")`) if this process isn't
reachable, rather than a generic 500.

## What it does (and does not do)

**Retrieval only** (DPR §20.5). Given a document's raw bytes, this service
rasterizes its pages and returns the page image(s) worth describing. It
never calls a vision LLM and never needs an `OPENROUTER_API_KEY` — that
happens one layer up, in `backend/app/services/colpali_service.py`, which
already has API-key access via this project's existing config
(`app/config.py`). Keeping the key out of this process means it's safe to
run this service with nothing but this directory's own venv — no
project secrets need to exist here at all.

### HTTP API

- **`GET /health`** — `{"status": "ok", "mps_available": bool}`. Never
  loads the model (model weights are a multi-GB download) — a fast
  reachability check only, so the backend can tell "not running" from
  "running" without paying for a full document round trip.

- **`POST /retrieve`** (`multipart/form-data`, field name `file`) —
  ```json
  {
    "filename": "example.pdf",
    "num_pages": 12,
    "pages": [
      {"page_number": 3, "image_base64": "<PNG bytes, base64, no data: URI prefix>"}
    ]
  }
  ```
  PDFs are rasterized page-by-page (`pypdfium2`); a plain image attachment
  is treated as a one-page "document". The `pages` list is capped at 4
  entries (`MAX_RETURNED_PAGES` in `main.py`) — see that file's docstring
  for the content-density selection rule used when a document has more
  pages than the cap allows returning. The model (`vidore/colqwen2-v1.0`,
  via `colpali-engine`) is only loaded when that selection actually runs —
  a document that already fits under the cap needs no scoring, so it never
  pays for a model load it doesn't need. This is why `GET /health` and a
  short-document `/retrieve` call both work immediately, without ever
  downloading model weights — verified manually this session:
  a synthetic single-page PNG and a synthetic 3-page PDF both round-tripped
  through the real `/retrieve` handler (real rasterization, real response
  shape) with no model weights present at all.

## Never part of `docker-compose up`

This directory is not referenced anywhere in `docker-compose.yml`, on
purpose. The deployed system behaves identically for every user regardless
of whether they personally have this service running — non-Mac and
Mac-without-the-service-started both degrade to Docling's plain text
extraction, with an honest, distinguishing message either way (DPR §20.4,
§18's dedicated risk entry for exactly this).
