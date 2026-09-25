# Searchly — Conversational Web-Grounded RAG Assistant

A conversational assistant that answers questions by searching the live web,
grounding every claim in real, cited sources — and, on top of that, can read
a document or image you attach, and decides for itself (or asks you, when
it's genuinely unsure) whether to answer from the web, from your document,
or from both. It remembers the conversation, cites its sources with a
"sources consulted" list beyond just what it quoted, and stays responsive
under concurrent traffic even when one of its four LLM providers is
rate-limited or down.

This file is meant to stand on its own — you should not need any other
document in this repository to understand, set up, or run the project.

## What this project is

Most chatbots either know nothing past a training cutoff, or bolt on search
without really grounding their answers in what search actually returned.
This one performs a real web search on every question, ranks and filters
the results, chunks and embeds the relevant content into a per-turn vector
store, retrieves the most relevant passages, and generates an answer that
cites specific sources for specific claims — plus a "sources consulted"
list showing everything that was actually searched, not just what got
quoted.

On top of that, you can attach a PDF or image to a message. The system
extracts its text (or, for scanned/image-heavy documents on a Mac, describes
its pages visually), then figures out — using an LLM classifier reasoning
over both your question and the document's content — whether to answer from
the document alone, from the web alone, from both together, or, if it
genuinely can't tell, to stop and ask you directly rather than guess.

## Features

- **Live web search grounding.** Every text question triggers a real Tavily
  search; results are ranked by keyword relevance (BM25), chunked, embedded,
  and retrieved before the model ever sees them — nothing is answered from
  the model's own training knowledge alone.
- **Conversational memory.** Multi-turn chat history is checkpointed per
  session (LangGraph's SQLite/in-memory checkpointer) and used to rewrite
  follow-up questions into standalone queries before searching.
- **Multi-provider LLM resilience.** Generation and query contextualization
  go through a fallback chain: **Gemini (pooled across up to 5 API keys) →
  Groq → OpenRouter → Hugging Face.** Gemini is tried first, directly,
  through its own quota-aware key pool; only when every Gemini key is
  exhausted for the day (or a real failure survives Gemini's own retries)
  does the turn fall through to a LiteLLM `Router` covering the other three
  providers. A turn only fails outright if all four are unavailable.
  *(An Ollama 3B local last-resort tier was considered and scoped early on,
  but deliberately never built — the 4-provider cloud chain has proven
  sufficient in every real test so far.)*
- **Embeddings have a fallback too.** Gemini embeds first, with its own
  per-key daily quota tracked separately from generation. If every key
  fails, the whole turn (retrieved chunks and the query, one model, never
  mixed) is re-embedded by a local `BAAI/bge-small-en-v1.5` model, baked
  into the Docker image at build time so it's never downloaded mid-request.
  If that also fails, the user gets an honest, specific message rather than
  a generic error.
- **Document and image ingestion.** Uploaded PDFs/images are parsed with
  **Docling** (fast, free, CPU-local text extraction) first; if extraction
  quality comes back poor (a scanned page, a chart-heavy image), it falls
  back to **ColPali/ColQwen** visual retrieval plus a vision-capable LLM
  description. **ColPali requires Apple Silicon (macOS)** and runs as a
  separate, manually-started process outside the main stack — see
  [Setup](#setup) below. On any other machine, or on a Mac where that
  process isn't running, the system does **not** refuse the document: it
  still runs Docling's plain-text extraction and tells you plainly that
  full scanned-document support isn't available right now, rather than
  failing or silently giving a worse answer.
- **Intelligent document routing.** When a question comes with an
  attachment, an LLM classifier decides — reasoning over the extracted
  content and your actual question — whether to answer `doc_only`,
  `web_only`, `both`, or, if genuinely ambiguous, to **pause and ask you**
  directly ("search the web, or answer only from your document?") rather
  than guess. If a web search then fails or comes back empty, the system
  never silently falls back to the document either — it tells you plainly
  and offers to use the document **only if you explicitly say yes**. Both
  of these are real pauses (not a canned message): the turn genuinely stops
  mid-flight and resumes exactly where it left off once you answer.
- **Adaptive answer depth.** The model is guided to judge how much detail a
  question and its retrieved sources actually warrant, rather than
  defaulting to either padded or overly terse answers — roughly two solid
  paragraphs for a substantive web-grounded question when the sources
  support it, roughly half a paragraph to one paragraph for a document-only
  answer (a narrower, single-source case), and always honoring an explicit
  request to keep an answer short.
- **Document-sourced citations you can actually use.** A citation that
  comes from your uploaded document (not a real URL) is never rendered as a
  dead link — it's shown as a distinct, honestly-labeled card that expands
  to show the actual excerpt the answer was grounded in.
- **Concurrent request handling**, Redis-backed caching and rate limiting,
  and full LangSmith tracing of every pipeline stage.

## Architecture overview

The whole pipeline is one LangGraph `StateGraph` — every stage below is a
node, and every branch is a conditional edge; there is no separate
orchestration/agent framework on top.

**A plain text turn:**

```
prompt → contextualize (rewrite follow-ups using history)
       → extract keywords (YAKE)
       → web search (Tavily, top 10)
       → rank/filter (BM25 against keywords)
       → chunk + embed (Gemini embeddings, local bge-small if Gemini fails) → retrieve (Chroma, per-turn collection)
       → generate (LLM gateway, cited answer)
       → assemble citations
       → persist turn (chat log + checkpointer)
```

**An attachment turn** branches immediately after intake, based on whether a
query accompanied the file:

```
attachment → docling_extract (+ ColPali fallback if extraction is poor)
           │
           ├── no query text → extract keywords from the document alone
           │                 → web search on those keywords
           │                 → answer strictly from web results
           │                   (the document is analyzed for keywords, but
           │                    never cited — there's no question to answer
           │                    "from" the document with)
           │
           └── query present → intent_classify (reasons over document + query)
                   ├── doc_only  → chunk/embed the document, retrieve, generate
                   ├── web_only  → keywords from document + query, web search, generate
                   ├── both      → document AND web results chunked/embedded together
                   └── ambiguous → PAUSE, ask the user (see below)

Either flow, if the web search step fails or returns nothing usable:
  → PAUSE, tell the user plainly, ask whether to use the document instead
```

**The pause/resume mechanism** is real, not a placeholder: both pause points
(the ambiguous-intent ask, and the search-failure document offer) call
LangGraph's `interrupt()`, which halts that turn's graph execution entirely.
The API response carries `awaiting_choice: {question, options}` instead of
an answer. The frontend renders one shared component for both asks. The
user's choice is sent to `POST /chat/resume`, which resumes the *same*
paused run via `Command(resume=choice)` — the graph picks up exactly where
it stopped, with the resumed choice routed the same way a confident
classification would have been.

**The LLM gateway fallback chain** (`app/llm_gateway/`): Gemini is tried
first, directly, outside the `Router` — its own quota tracking (Redis-backed,
per-key, per-day) stays untouched and accurate this way. Only on real
failure does a turn fall through to a `litellm.Router` covering Groq
(primary fallback), then OpenRouter and Hugging Face (secondary fallback
pool). The intent classifier deliberately skips Gemini entirely (Groq →
OpenRouter → HF only) to conserve the tighter Gemini daily quota for actual
answer generation.

## Setup

**Prerequisites:** Python 3.13+, Node.js 20+, Redis (`brew install redis &&
redis-server`, or let Docker Compose run it for you).

### 1. Environment variables

```bash
cp .env.example .env
```

Then edit `.env` **at the repo root** (not `backend/.env` — `app/config.py`
resolves it relative to the repo root regardless of which directory you run
commands from). Every variable below is optional for local development —
the app boots and the full test suite passes with none of them set; live
external calls simply won't work until the relevant key is filled in.

| Variable | Required for | Notes |
|---|---|---|
| `GOOGLE_API_KEY` | Gemini generation + embeddings | From [Google AI Studio](https://aistudio.google.com/) |
| `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3`, ... | Extra Gemini quota | Optional, any number, each ideally from a separate Google account/project (each has its own 20 calls/day cap) — this project runs with 5 keys, ~100 calls/day pooled |
| `TAVILY_API_KEY` | Live web search | From [Tavily](https://tavily.com/) |
| `GROQ_API_KEY` | 1st LLM gateway fallback | From [Groq](https://console.groq.com/) |
| `OPENROUTER_API_KEY` | 2nd LLM gateway fallback | From [OpenRouter](https://openrouter.ai/) — only genuinely free (`:free`) models are used |
| `HUGGINGFACE_API_KEY` | 3rd LLM gateway fallback | From [Hugging Face](https://huggingface.co/settings/tokens) |
| `LANGCHAIN_API_KEY`, `LANGCHAIN_TRACING_V2`, `LANGCHAIN_PROJECT` | LangSmith tracing (optional) | Set `LANGCHAIN_TRACING_V2=true` to enable |
| `DATABASE_URL` | Chat log storage | Defaults to local SQLite (`sqlite:///./app.db`) |
| `REDIS_URL` | Caching + rate limiting | Defaults to local Redis |
| `COLPALI_SERVICE_URL` | Scanned-document visual fallback (optional) | Defaults to `http://host.docker.internal:8077`; see below |

Any provider whose key is left blank is simply skipped in the gateway's
fallback chain — the app degrades gracefully rather than failing to start.

### 2. Database migrations — automatic, no manual step

The chat log's schema (SQLite + SQLAlchemy) migrates itself on startup: the
backend checks, via SQLAlchemy's `inspect()`, whether each column it needs
already exists on the real database, and adds any that are missing with a
plain `ALTER TABLE ... ADD COLUMN` before the app starts serving requests.
A brand-new database gets the full schema directly; an existing one
(including this project's own local dev database) gets upgraded in place
with zero data loss. There is no separate migration command to run.

### 3. Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Runs on `http://localhost:8000`. Interactive API docs at
`http://localhost:8000/docs`. Health check:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api/*` to the
backend on port 8000, so no CORS configuration is needed in dev.

### 5. ColPali host-side service — optional, macOS + Apple Silicon only

Scanned/image-heavy document support needs Apple's Metal (MPS) backend to
run at a usable speed, which does not exist on Linux at any `torch`
version — so this piece cannot run inside the project's own Docker
container, and instead runs as a small standalone process, in its own
virtual environment, directly on a Mac:

```bash
cd colpali_host
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

Runs on a fixed port, `8077`, called over plain HTTP by the backend
(`http://localhost:8077` if the backend also runs outside Docker;
`http://host.docker.internal:8077` — the default — if the backend runs in
Docker and this process runs on the host). This is entirely optional and
developer-machine-only: forgetting to start it, or running on a non-Mac
machine, is never an error — the backend detects either case and falls
back to plain Docling text extraction with an honest, distinguishing
message either way. Full detail (the HTTP API, how page selection works,
why it's structured this way) is in `colpali_host/README.md`.

### 6. Running the whole stack with Docker Compose

```bash
docker-compose up --build
```

Starts Redis, the backend, and the frontend (served behind nginx, which
reverse-proxies `/api/*` to the backend). Visit `http://localhost:8080` for
the app, `http://localhost:8000/docs` for the raw API. Chat history and the
LangGraph checkpointer persist in a named Docker volume (`backend_data`),
surviving `docker-compose restart`. The ColPali service (step 5) is
deliberately **not** part of this stack — it's never started by
`docker-compose up`, on purpose, so the deployed system behaves identically
for every user regardless of whether they personally have it running.

The backend image's build also downloads the local fallback embedding
model (`BAAI/bge-small-en-v1.5`, used only if every Gemini embedding key
fails) — a one-time network fetch baked into the image itself, not
something that happens on every container start. This makes the first
`--build` slower; rebuilds after an app-code-only change reuse that layer
from cache and don't re-download it.

## API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/chat` | `POST` | Single prompt, non-streaming → `{answer, citations, sources_consulted, session_id}` |
| `/chat/stream` | `POST` | Same, as Server-Sent Events — real `status` events as the pipeline progresses, then a final `done` event. What the frontend actually uses for text-only turns. |
| `/chat/batch` | `POST` | Multiple prompts, run concurrently |
| `/chat/attachment` | `POST` | Multipart file upload (`file`, optional `message`, optional `session_id`) — the attachment/multi-modal entry point. An empty/absent `message` is a valid, first-class "file only, no question" turn. May return `awaiting_choice` instead of an answer if the turn pauses on the ambiguous-intent ask or the search-failure document offer. |
| `/chat/resume` | `POST` | Resumes a turn paused by `/chat/attachment` — body `{session_id, choice}`. 404 if that session isn't actually paused on a pending choice. |
| `/sessions` | `GET` | List all sessions (id, title, last-updated) |
| `/sessions/{id}/history` | `GET` | Full message history for one session |
| `/sessions/{id}` | `PATCH` | Rename a session — body `{"title": "..."}` (1–120 chars); 404 if it doesn't exist |
| `/sessions/{id}` | `DELETE` | Delete a session |
| `/health` | `GET` | Liveness check |

### Daily generation quota and the Gemini key pool

Gemini's free tier allows a small number of `generateContent` calls per day
(20 per model per Google Cloud project). `app/services/gemini_key_pool.py`
pools however many keys you configure and tries each one, in order, until
one has quota left — each key tried at most once per call, so there's no
retry storm, and a real outage is never masked by silently cycling through
keys. Every call is counted in Redis per key, including a `503` "high
demand" response — Google charges those to the daily quota too — so an
overloaded Gemini genuinely burns the shared budget through retries, which
is why a `503` is retried once (a short pause), not repeatedly.

When every configured key is spent, the app refuses a turn it can't finish
rather than silently degrading: `/chat` and `/chat/batch` return **HTTP
429** with `{"code": "daily_quota_exhausted", "detail": ...}` and a
`Retry-After` header; `/chat/stream` sends an `error` event with the same
code and message. The quota resets at midnight Pacific Time, per Google's
own documentation.

## Known limitations

Stated plainly, not buried:

- **ColPali (scanned/image-document visual fallback) is Apple-Silicon-Mac
  only.** It cannot run on Linux, Windows, or Intel Macs at any `torch`
  version — this is a hardware/driver limitation (Apple's Metal API), not a
  missing setup step. On any other machine, the system still extracts what
  it can with plain Docling text extraction and says so plainly, rather
  than refusing the document or failing silently.
- **The keyword-coverage scoring has a known rubric quirk.** The automated
  eval harness checks whether an answer's text contains the literal words
  YAKE extracted from the question itself. A well-written, well-cited
  answer that addresses a topic through synonyms or restructuring — rather
  than repeating the question's exact stem words ("differences,"
  "advancements," "latest") — can score lower than its actual quality
  warrants. Reviewed manually against several of the lowest-scoring
  prompts; the answers themselves were judged reasonable in every case
  checked.
- **Ollama is deferred, not built.** An early design considered a local
  Ollama 3B model as an absolute last-resort fallback behind the cloud
  provider chain. It was never implemented — no code path attempts it. The
  4-provider cloud chain (Gemini → Groq → OpenRouter → Hugging Face) has
  proven sufficient in every real test so far; this may be revisited if
  that chain is ever observed failing outright.
- **The citation-validity judged sample is partial, not exhaustive.** Of
  the 14 fixed evaluation prompts, citation validity (an LLM judging
  whether every cited sentence is genuinely supported by its source
  excerpts) has been checked on 10 — real result: 123 of 124 judged
  sentences supported (99.2%). The remaining 4 haven't been judged yet, for
  quota-budget reasons (judging costs extra LLM calls on top of
  generation); this is an accepted, tracked gap, not a hidden one.
- **No guardrails or content moderation of any kind.** No topic
  restriction, PII scrubbing, or prompt-injection delimiting — this was a
  deliberate scope decision for this project, not an oversight. The
  ask-don't-guess/pause behaviors described above are reliability logic
  (what the system does when it lacks enough information), not content
  moderation.
- **Indirect prompt injection via retrieved web content is a real,
  unmitigated risk.** A search result could in principle contain text
  attempting to redirect the model's behavior. This is a known, explicitly
  accepted risk for this project's current scope, not something silently
  overlooked.
- **No authentication.** There is no per-user identity or access control —
  every session is visible to whoever can reach the API.

## Testing

From `backend/`, with the virtual environment active:

```bash
pytest
```

The full suite — **284 tests passing** as of this writing — runs entirely
against mocks for external calls (Tavily, Gemini, the gateway providers);
no live keys or network access are needed. Live-only tests are excluded by
default and run separately:

```bash
pytest -m live
```

### Answer-quality evaluation harness

Makes real Tavily + Gemini calls — needs real API keys in `.env` and Redis
running. Scores two things against a fixed set of 14 real prompts: keyword/
topic coverage (does the generated answer actually address the terms
extracted from the question — last recorded result: 80.5%, against an 85%
target, see Known Limitations above for the main reason it falls short),
and citation validity (does every cited sentence hold up against its
source, LLM-judged — currently checked on 10/14 prompts, 99.2% of judged
sentences supported). Both figures were recorded on 2026-09-22, before two
later changes to the answer prompt (adaptive depth guidance, then source
publish dates and a recency rule), so a new run's numbers are not directly
comparable to them until the full 14-prompt eval is re-run to set a new
baseline.

```bash
cd backend
python -m eval.run_eval              # sized to today's remaining Gemini quota
python -m eval.run_eval --reserve 6  # calls to leave untouched (default 6)
python -m eval.run_eval --judge all  # citation-judge every prompt, not just the fixed sample
python -m eval.run_eval --fresh      # ignore saved results, start over
```

The run stops itself after 3 failed prompts in a row (Gemini charges failed
`503` responses to the daily quota too, so pressing on during an outage
only burns it for nothing). Results accumulate in `backend/eval/results.json`
across invocations — already-finished prompts are skipped on the next run,
so the full 14 completes across as many days as the shared quota needs.

## Free tier, everywhere — by design

This entire project runs on free tiers, on every external service it uses,
as a deliberate constraint: Gemini's free API tier (pooled across multiple
keys to stretch the daily cap), Groq's free tier, OpenRouter's `:free`
model pool specifically (never a paid model), Hugging Face's free Inference
Providers routing, Tavily's free search tier, and LangSmith's free tracing
tier. No paid infrastructure, no always-on GPU hosting (the ColPali visual
fallback runs on a developer's own Mac hardware instead of a rented GPU
instance, a deliberate cost decision), and no billing is ever triggered by
running this project as documented.
