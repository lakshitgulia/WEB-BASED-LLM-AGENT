# Web-Grounded RAG Assistant

A conversational, web-search-grounded RAG service. See [DPR_internship.docx](DPR_internship.docx)
for the full architecture, tech stack, and design rationale.

**Status:** Phase 1 (Foundations) complete — project scaffold, config, external API
connectivity smoke tests, and LangSmith tracing wiring. The retrieval pipeline, chat
memory, and UI are not yet implemented.

## Prerequisites

- Python 3.11+

## Setup

From the repository root:

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp ../.env.example ../.env
```

Edit `.env` (in the repo root) and fill in `GOOGLE_API_KEY` / `TAVILY_API_KEY` /
`LANGCHAIN_API_KEY` if you want to exercise live external API calls. All variables
are optional for local development — the app boots and the test suite passes with
none of them set.

## Running the dev server

From `backend/`, with the virtualenv active:

```bash
uvicorn app.main:app --reload
```

Then check the health endpoint:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Interactive API docs are auto-generated at `http://127.0.0.1:8000/docs`.

## Running tests

From `backend/`, with the virtualenv active:

```bash
pytest
```

- `tests/test_health.py` always runs (no external dependencies).
- `tests/test_connectivity.py` checks LangSmith config wiring unconditionally, and
  skips the live Gemini/Tavily calls automatically if `GOOGLE_API_KEY` /
  `TAVILY_API_KEY` are not set in the environment.

## Project structure

See `DPR_internship.docx` §14 for the full target structure. `graph/`, `services/`,
`memory/`, and `core/` currently contain stub modules — they are implemented in
later phases (see §15 Development Roadmap).
