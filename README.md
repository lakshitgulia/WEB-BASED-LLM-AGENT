# Web-Grounded RAG Assistant

A conversational, web-search-grounded RAG service with a custom React frontend. See
[DPR.md](DPR.md) for the full architecture, tech stack, and design rationale —
**§15 "Development Roadmap & Current Status" is the section to check for what
phase the project is actually in.**

**Status:** Phase 7 (production hardening) — backend pipeline, conversational
memory, concurrency/rate-limiting, and the full 6-screen frontend (designed in
Google Stitch, built in React) are all implemented. See DPR.md §15 for exactly
what's open.

## Prerequisites

- Python 3.13+
- Node.js 20+
- Redis (for caching + rate limiting) — `brew install redis && redis-server`,
  or let Docker Compose run it (see below)
- (Optional, for live search/generation) a Google AI Studio API key and a
  Tavily API key

## Setup

From the repository root:

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp ../.env.example ../.env
```

Edit `.env` **(in the repo root — not `backend/.env`)** and fill in
`GOOGLE_API_KEY` / `TAVILY_API_KEY` / `LANGCHAIN_API_KEY` if you want to
exercise live external API calls. All variables are optional for local
development — the app boots and the test suite passes with none of them set.
`app/config.py` resolves `.env` relative to the repo root regardless of which
directory you run commands from.

```bash
cd ../frontend
npm install
```

## Running the app locally (without Docker)

Two processes, in separate terminals:

```bash
# Terminal 1 — backend, from backend/ with the virtualenv active
uvicorn app.main:app --reload
```

```bash
# Terminal 2 — frontend dev server, from frontend/
npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api/*` to the
backend on port 8000 (see `frontend/vite.config.js`), so the frontend never
needs CORS configuration in dev.

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Interactive API docs are auto-generated at `http://127.0.0.1:8000/docs`.

## Running the whole stack with Docker Compose

```bash
docker-compose up --build
```

Starts Redis, the backend, and the frontend (served behind nginx, which also
reverse-proxies `/api/*` to the backend — see `frontend/nginx.conf`). Visit
`http://localhost:8080` for the app, `http://localhost:8000/docs` for the raw
API. Chat history and the LangGraph checkpointer persist in a named Docker
volume (`backend_data`), so they survive `docker-compose restart`.

## API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/chat` | `POST` | Single prompt, non-streaming — `{answer, citations, sources_consulted, session_id}` |
| `/chat/stream` | `POST` | Same, as Server-Sent Events — `status` events as the pipeline actually progresses, then a final `done` event |
| `/chat/batch` | `POST` | Multiple prompts, run concurrently |
| `/sessions` | `GET` | List all sessions (id, title, last-updated) |
| `/sessions/{id}/history` | `GET` | Full message history for one session |
| `/sessions/{id}` | `PATCH` | Rename a session — body `{"title": "..."}` (1–120 chars); 404 if it doesn't exist |
| `/sessions/{id}` | `DELETE` | Delete a session |
| `/health` | `GET` | Liveness check |

### Daily generation quota and the Gemini key pool

Gemini's free tier allows a small number of `generateContent` calls per day
(20 per model per Google Cloud project — `GENERATION_QUOTA_PER_DAY` in
`.env`, default 20, applied **per key**). `app/services/gemini_key_pool.py`
is the one place that chooses which key serves a call. Put a second key from a
**separate Google account/project** in `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3`, …
(any number, read in numeric order; two keys from the same project share one
cap) and the pool uses the primary until its daily quota is spent, then falls
back to the next — each key tried at most once
per call, so there is no retry storm, and a real outage is never masked by
switching keys. Every call is counted in Redis per key, including retries —
and including attempts Gemini answers with a 503 "high demand": Google
charges those to the daily quota too (observed 2026-09-20), so an overloaded
Gemini burns the budget through retries — so a 503 is retried once (after a
5s pause), not twice, while other transient errors get up to 3 attempts.

When every key is spent the app refuses a turn it can't finish: `/chat` and
`/chat/batch` return **HTTP 429** `{"code": "daily_quota_exhausted", "detail": ...}`
with a `Retry-After` header, and `/chat/stream` sends an `error` event with the
same code and message. The limit resets at midnight Pacific Time (per Google's
documentation).

Any other failure on `/chat/stream` reaches the client only as a generic
`internal_error` event; the full exception is logged server-side.

## Running tests

From `backend/`, with the virtualenv active:

```bash
pytest
```

The whole suite (mocked Tavily/Gemini — no live keys or network needed)
should pass. `-m live` tests are excluded by default (`pytest.ini`) and only
run with real keys set:

```bash
pytest -m live
```

## Running the answer-quality evaluation harness

Makes real Tavily + Gemini calls — needs real API keys in `.env` and Redis up.
See DPR.md §12/§17 for the scoring methodology and the >=85% target.

```bash
cd backend
python -m eval.run_eval            # sized to today's remaining quota
python -m eval.run_eval --reserve 6   # calls to leave untouched across all keys (default 6)
python -m eval.run_eval --judge all   # citation-judge every prompt, not just the fixed sample of 4
python -m eval.run_eval --fresh       # ignore saved results, start over
```

Keyword coverage is measured on all 14 prompts; citation validity (LLM judge)
only on a fixed sample of 4 by default (`--judge all` for every prompt), because
the free tier's daily quota is shared by generation and judging. The run stops
itself after 3 failed prompts in a row — Gemini charges failed (503) requests to
the quota, so pressing on during an outage only burns it. Results accumulate in `eval/results.json` and finished
prompts are skipped on the next invocation, so the full 14 completes across as
many days as the quota needs.

## Project structure

See `DPR.md` §14 for the current, accurate structure (backend services,
frontend components, eval harness, Docker files).
