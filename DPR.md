# Conversational Web\-Grounded RAG Assistant

Detailed Project Report (DPR) · GenAI Internship Project · Prepared for build\-out with Claude Code · September 2026

## Executive Summary

This project builds a **conversational, web\-grounded question\-answering system** — a Gemini\-style assistant that, for any user prompt, extracts keywords, performs live web search, retrieves and ranks the most relevant results, chunks and embeds their content, retrieves the most relevant passages, and generates a grounded answer with explicit source citations. Unlike a static RAG system over a fixed document set, retrieval here happens **live against the open web on every query**, which is the core technical challenge and the main evaluation focus of this project.

Two capabilities are treated as first\-class requirements rather than add\-ons: **multi\-request concurrency** (many prompts, each with their own keywords, processed in parallel without one slow request blocking another) and **conversational memory** (the assistant remembers prior turns in a session and can answer follow\-up questions like "what about its competitors?" using that history).

The system is built on **LangChain \+ LangGraph** for orchestration, **LangSmith** for observability/tracing, **Google Gemini** for reasoning, embeddings and answer synthesis, **Tavily** for web search, and **Chroma** as the vector store — all chosen for being well\-documented, low\-setup, and standard in current industry GenAI stacks, which matches the "easy but industry\-ready" brief.

## 1\. Objective & Scope

**Primary objective:** Deliver a backend service (with a lightweight demo UI) that takes a natural\-language prompt, searches the live web, grounds its answer in the top matching results, and returns a cited answer — while supporting multi\-turn conversations and concurrent multi\-user traffic.

**In scope**

- Single\-turn and multi\-turn (chat history aware) question answering.
- Live web search grounding (not a static/offline knowledge base).
- Keyword extraction from the prompt and keyword\-driven relevance scoring of search results.
- Chunking, embedding, and vector retrieval over the *content fetched at query time*.
- Citation of every claim back to a source URL.
- Concurrent handling of multiple prompts/sessions.
- Tracing/observability via LangSmith.

**Out of scope (v1)**

- Multi\-modal input (images, PDFs uploaded by the user) — noted as a future enhancement.
- Fine\-tuning any model — the project is orchestration\- and retrieval\-focused, not model training.
- Enterprise SSO/auth — a simple API\-key or session\-token scheme is assumed sufficient for an internship deliverable.

## 2\. Problem Statement

General\-purpose LLMs answer from frozen training data and cannot reliably discuss recent events, prices, releases, or anything post\-dating their knowledge cutoff. Pointing an LLM at raw search results also does not solve this well on its own: the top 10 results are noisy, only partially relevant, and too large to paste directly into a prompt. The system therefore needs a **retrieval layer between search and generation** — one that filters results down to the passages that actually match the user's intent (via keyword scoring and semantic similarity) before the LLM ever sees them. This is what separates a "search\-then\-summarize" toy from an industry\-style **Retrieval\-Augmented Generation (RAG)** pipeline, and it is the reason the project centers on LangChain/LangGraph rather than a single prompt\-and\-search script.

## 3\. High\-Level Architecture

The system is a **LangGraph state machine** invoked once per user turn. Each node is a discrete, independently testable step; state flows through all of them and accumulates the final answer plus its citations.

| \# | Stage | What happens | Key technology |
| --- | --- | --- | --- |
| 1 | **Session intake** | Incoming prompt is attached to a `session_id` (new or existing); prior turns are loaded from persisted chat history. | FastAPI, LangGraph checkpointer |
| 2 | **Query contextualization** | If the prompt depends on prior turns ("what about *its* revenue?"), an LLM call rewrites it into a standalone query using recent chat history. Skipped for self\-contained prompts. | Gemini (`gemini-2.5-flash`) |
| 3 | **Keyword extraction** | The standalone query is reduced to its key terms/phrases. | YAKE |
| 4 | **Web search** | The keyword\-enriched query is sent to a search API; top 10 results (title, URL, snippet, full content) are fetched. | Tavily Search API |
| 5 | **Keyword\-based ranking/filtering** | Each of the 10 results is scored against the extracted keywords (weighted term\-overlap); low\-relevance results are dropped, the rest are ordered. | Custom scoring (rank\-bm25 / rapidfuzz) |
| 6 | **Chunk \+ embed** | Surviving result content is split into overlapping chunks and embedded. | LangChain text splitters, Gemini Embeddings |
| 7 | **Vector store \+ retrieve** | Chunks are written to a per\-query Chroma collection; a similarity search against the (contextualized) query pulls the top\-k most relevant chunks. | Chroma |
| 8 | **Answer generation** | Gemini synthesizes an answer strictly from the retrieved chunks (\+ recent chat history for tone/continuity), citing sources inline. | Gemini (`gemini-2.5-flash` / `gemini-2.5-pro`) |
| 9 | **Citation assembly** | Chunk\-level source metadata (URL, title) is mapped to the citation markers in the answer and returned as a structured reference list. | Custom post\-processing |
| 10 | **Persist turn** | The user message, assistant answer, and references are appended to the session's chat history store. | Postgres/SQLite \+ LangGraph checkpointer |

All nine processing nodes (2–9) are wrapped in a single **LangGraph `StateGraph`**, which is what makes step 4 (concurrency) and the chat\-history behavior in step 1–2 straightforward rather than bolted on.

## 4\. Conversational Memory & Chat History Design

This is a first\-class part of the architecture, not a bonus feature, because it changes step 2 (query contextualization) and step 8 (generation) directly.

### 4\.1 Two layers of memory

**Short\-term (thread/session) memory** — the conversation state for one chat session (its message list). This is handled natively by **LangGraph's checkpointer** mechanism: the graph is compiled with a checkpointer, and every `invoke()` call is scoped to a `thread_id` (\= our `session_id`). The checkpointer automatically persists and reloads the full message state for that thread, so "remembering the previous prompt" requires no custom code — it's a built\-in LangGraph capability.

- **Development:** `InMemorySaver` (in\-process, resets on restart).
- **Production:** `PostgresSaver` (via `langgraph-checkpoint-postgres`) — durable, survives restarts, works across multiple backend instances since state lives in the shared database, not in a process's memory. `RedisSaver` is a documented alternative if lower latency than Postgres is needed.

**Long\-term (cross\-session) memory** *(optional, phase 2)* — facts that should persist for a user across *different* conversations (e.g., "I'm usually asking about the fintech industry"). LangGraph exposes this via a separate **`Store`** abstraction (`InMemoryStore` / `PostgresStore`), which supports semantic search over saved memories. Recommended as a stretch goal, not required for the internship deliverable.

### 4\.2 Query contextualization (making follow\-ups work)

A raw follow\-up like "what about its main rival?" cannot be usefully keyword\-extracted or web\-searched on its own — "its" and "rival" are meaningless without context. Before keyword extraction, a small LLM node inspects the last few turns (trimmed via LangChain's `trim_messages` to stay within a token budget) and rewrites the prompt into a standalone question when needed (e.g., → "Who is Tesla's main rival in the EV market?"). This is the same pattern LangChain documents as a "history\-aware retriever" for conversational RAG, implemented here as an explicit graph node so it is traceable in LangSmith like every other step.

### 4\.3 Storage schema (application\-level chat log)

The LangGraph checkpointer is the *execution* source of truth, but it stores LangChain message objects, not a clean, queryable log for a UI or an audit trail. A small relational schema is kept alongside it for that purpose:

| Table | Key columns | Purpose |
| --- | --- | --- |
| `sessions` | `session_id`, `user_id`, `created_at`, `title` | One row per conversation |
| `messages` | `message_id`, `session_id`, `role`, `content`, `created_at` | Every user/assistant turn |
| `citations` | `citation_id`, `message_id`, `url`, `title`, `snippet` | References attached to an assistant message |

This doubles as the data the frontend reads to render chat history, independent of LangGraph internals.

### 4\.4 History window & cost control

Chat history is not replayed in full on every turn — only the last *N* turns (configurable, default 6) or a token budget (e.g., 3,000 tokens) is passed into the contextualization and generation prompts, using `trim_messages`. For longer sessions, LangGraph's summarization pattern (periodically collapsing older turns into a running summary message) is the documented upgrade path and is noted as a phase\-2 item.

## 5\. Component\-by\-Component Design Notes

**Keyword extraction (step 3).** YAKE (`yake` package) is unsupervised, needs no training data or API call, and is fast enough to run per\-request. It returns ranked keyword/keyphrase candidates directly from the (contextualized) query text. `KeyBERT` (embedding\-based) is noted as a drop\-in upgrade if YAKE's precision proves insufficient in testing — both share a simple `extract(text) -> list[str]` interface in the codebase so swapping is a one\-line change.

**Web search (step 4).** Tavily is purpose\-built for LLM pipelines: it returns already\-cleaned page content (not raw HTML), and its `langchain-tavily` package integrates directly as a LangChain tool. Key call parameters: `max_results=10`, `search_depth="advanced"` (deeper crawl/ranking than the default), `include_raw_content="markdown"` (fetches full article text, not just a snippet, so there is real content to chunk).

**Keyword\-based ranking/filtering (step 5).** Tavily already returns a relevance\-ordered list, but the project explicitly asks for keyword matching against the 10 results, so each result's content is scored by weighted keyword overlap (`rank-bm25` for a proper BM25 score, or a simpler TF count as a first pass) against the extracted keywords, and results below a relevance threshold are dropped before the (paid/rate\-limited) embedding step — this also reduces embedding API calls and cost.

**Chunking (step 6).** LangChain's `RecursiveCharacterTextSplitter`, \~500–800 characters per chunk with \~100\-character overlap — the standard, well\-tested default for this kind of short\-lived, article\-length content.

**Embedding (step 6–7).** `gemini-embedding-001` via `langchain-google-genai`'s `GoogleGenerativeAIEmbeddings` — Google's current generally\-available embedding model, with configurable output dimensionality (768 is a good balance of quality vs. storage for this use case). **Volume must be bounded before any embedding call is made**, not left to whatever a full page of raw content happens to produce: each surviving result's content is truncated to a configurable maximum (e.g. \~4,000 characters) before chunking, and the total chunk count for a single query is capped at a configurable ceiling (e.g. \~40–50 chunks), trimming the lowest\-signal chunks first if exceeded. This was discovered to be load\-bearing during Phase 2 build\-out — Tavily's `include_raw_content="markdown"` can return an entire long article (e.g. a full Wikipedia page) for one of the 10 results, which at default chunk sizes produces enough chunks to exceed the free\-tier embedding quota (100 requests/minute) in a single query if each chunk is embedded as its own API call. Embedding calls should also be batched (multiple chunks per API call, up to the provider's batch limit) rather than issued one\-per\-chunk, both to reduce request count against the quota and for latency.

**Vector store (step 7).** Chroma, run embedded (no separate server) with a **fresh, namespaced collection per query** (`collection_name = f"{session_id}:{turn_id}"`), so different users' and different turns' retrieved web content never mix, and collections can be dropped after the turn completes (or kept briefly for the session so a same\-turn follow\-up can re\-use already\-embedded content instead of re\-searching). This keeps Chroma's footprint small and avoids one user's search results leaking into another's answer.

**Answer generation (step 8).** `ChatGoogleGenerativeAI` (`gemini-2.5-flash` by default for cost/latency; `gemini-2.5-pro` selectable for higher\-stakes answers) is prompted with: the retrieved chunks (each tagged with a citation index and its source URL), the trimmed chat history, and strict instructions to answer only from the provided chunks and to mark every factual claim with a `[n]` citation. A structured\-output schema (via LangChain's `with_structured_output`, Pydantic model `{answer: str, citations: list[{index, url, title}]}`) is used so the API response is machine\-parseable rather than regex\-scraped from free text.

**Orchestration (LangGraph).** Each stage above is a node in a `StateGraph`; the shared `GraphState` (a `TypedDict`/Pydantic model) carries the prompt, standalone query, keywords, raw search results, filtered results, chunks, retrieved chunks, chat history, and final answer. Using a graph (rather than a linear function chain) is what makes step 9's batch/concurrency model and future extensions (e.g., a conditional edge that skips web search for purely conversational replies like "thanks\!") straightforward.

**Observability (LangSmith).** Every graph run — including web search calls, per\-node latency, token usage, and the final generation call — is traced automatically by setting `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, and `LANGCHAIN_PROJECT`; no code changes are needed beyond using LangChain/LangGraph's own model and tool wrappers, which is one of the reasons the whole pipeline is built on LangChain primitives rather than calling the Gemini/Tavily SDKs directly.

## 6\. Technology Stack

| Layer | Library / Service | Role |
| --- | --- | --- |
| Orchestration | `langchain`, `langgraph` | Pipeline definition, state management, chat\-history\-aware graph execution |
| LLM (reasoning \+ generation) | `langchain-google-genai` → Gemini (`gemini-2.5-flash`, `gemini-2.5-pro`) | Query contextualization, final answer synthesis |
| Embeddings | `langchain-google-genai` → `gemini-embedding-001` | Vectorizing chunks and queries |
| Web search | `langchain-tavily` (Tavily Search API) | Live top\-10 web results with full content |
| Keyword extraction | `yake` (optional upgrade: `keybert`) | Extracting key terms from prompts |
| Result ranking | `rank-bm25` | Scoring the 10 results against keywords |
| Vector store | `chromadb` (via `langchain-chroma`) | Storing/retrieving embedded chunks |
| Chat history persistence | `langgraph-checkpoint-postgres` (or `-sqlite` for dev) | Short\-term/session memory |
| Application data | PostgreSQL (prod) / SQLite (dev), `SQLAlchemy` | Sessions, messages, citations log |
| Caching / rate limiting | `redis`, `redis-py` | Search\-result cache, distributed concurrency limits |
| Backend API | `FastAPI`, `uvicorn` | Async HTTP service, request validation |
| Config & secrets | `pydantic-settings`, `python-dotenv` | Environment\-based configuration |
| Retries/backoff | `tenacity` | Resilient external API calls |
| Observability | `LangSmith` (`langsmith` SDK, auto\-instrumented) | Tracing, latency, token/cost monitoring |
| Frontend (demo) | `Streamlit` | Chat\-style UI hitting the FastAPI backend |
| Testing | `pytest`, `pytest-asyncio`, `pytest-mock` | Unit/integration tests with mocked external APIs |
| Containerization | `Docker`, `docker-compose` | Reproducible local \+ deployment environment |

## 7\. External APIs & Credentials Required

| Provider | Used for | Notes |
| --- | --- | --- |
| Google AI Studio (Gemini API) | Chat generation \+ embeddings | One API key covers both `ChatGoogleGenerativeAI` and `GoogleGenerativeAIEmbeddings`; free tier is sufficient for development |
| Tavily | Web search | Free tier (\~1,000 searches/month) is enough for development and demo traffic |
| LangSmith | Tracing/observability | Free tier covers an internship\-scale project; optional but strongly recommended for debugging the pipeline |
| PostgreSQL / Redis | Persistence & caching | Self\-hosted via Docker Compose for development — no external account needed |

All keys are supplied at runtime via environment variables (`GOOGLE_API_KEY`, `TAVILY_API_KEY`, `LANGCHAIN_API_KEY`) — never hard\-coded — as detailed in §11.

## 8\. Data Storage Architecture

| Store | Technology | Scope / Lifetime | Contents |
| --- | --- | --- | --- |
| Conversation state (execution) | LangGraph checkpointer (Postgres/SQLite) | Per `thread_id`, durable | Full LangChain message objects per turn |
| Chat log (application) | PostgreSQL/SQLite (`sessions`, `messages`, `citations`) | Durable, queryable by the UI | Clean turn\-by\-turn log with citations, for display/audit |
| Vector store | Chroma | Per query/turn, short\-lived (minutes–hours) | Embedded chunks of *that turn's* web search content |
| Cache | Redis | TTL\-based (e.g., 1 hour) | Cached Tavily results for repeated/similar queries, to cut cost and latency |
| Rate\-limit counters | Redis | Rolling window | Per\-API\-key/user request counters for throttling |

The vector store is intentionally **not** a long\-lived knowledge base here — the project's own brief is "search the live web every time," so persisting embeddings beyond a session provides little value and adds staleness risk; the durable stores are the chat log and (optionally) long\-term memory, not the web content itself.

## 9\. API Design

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/chat` | `POST` | Single prompt: `{session_id?, message}` → creates/continues a session, runs the graph, returns `{answer, citations, session_id}` |
| `/chat/batch` | `POST` | Multiple prompts in one call: `{requests: [{session_id?, message}, ...]}` → runs them concurrently, returns one result per request in the same order |
| `/sessions/{session_id}/history` | `GET` | Full chat history (messages \+ citations) for a session, for the UI |
| `/sessions/{session_id}` | `DELETE` | Clears a session's history/state |
| `/health` | `GET` | Liveness/readiness check |

Interactive API documentation is generated automatically by FastAPI (`/docs`, OpenAPI schema) with no extra work.

## 10\. Concurrency, Traffic Handling & Scalability

The requirement to "handle multiple prompts with multiple keywords at once" is addressed at three levels:

1. **Within a request:** FastAPI is fully async; each `/chat` call awaits I/O (LLM calls, search, embedding) without blocking the event loop, so many single\-prompt requests are already served concurrently by one process.
2. **Batch requests:** `/chat/batch` fans out with `asyncio.gather`, bounded by an `asyncio.Semaphore` (default 5–10 concurrent graph executions) so one burst of prompts cannot exhaust the Gemini/Tavily rate limits shared by every user.
3. **Across processes/machines:** the service is kept **stateless** — all durable state (chat history, checkpoints, cache, rate\-limit counters) lives in Postgres/Redis, not in process memory — so it can be horizontally scaled by simply running more `uvicorn`/container replicas behind a load balancer. `tenacity`\-based retry/backoff absorbs transient 429s from Gemini/Tavily instead of failing the request outright.

A task\-queue layer (Celery or RQ with Redis as the broker) is documented as a phase\-2 upgrade for very high volume — it is not required for an internship\-scale deliverable, since individual graph runs complete in a few seconds and don't need out\-of\-request\-cycle processing, but the stateless design above means adding it later requires no architecture change.

## 11\. Security & Configuration Management

- All secrets (`GOOGLE_API_KEY`, `TAVILY_API_KEY`, `LANGCHAIN_API_KEY`, database URLs) are read via `pydantic-settings` from environment variables / a local `.env` file (git\-ignored); a checked\-in `.env.example` documents the required variables without values.
- Basic per\-API\-key or per\-session rate limiting (Redis\-backed) protects both the backend's own uptime and the (metered) Gemini/Tavily quotas.
- Input validation on every endpoint via Pydantic request models; prompt length capped to prevent abuse.
- No user\-supplied content is ever interpolated into a shell command or file path — search/LLM inputs are treated strictly as data.

## 12\. Testing Strategy

| Layer | Approach |
| --- | --- |
| Unit tests | Keyword extraction, ranking/scoring, chunking — pure functions, no network calls |
| Integration tests | Each graph node tested with **mocked** Tavily/Gemini responses (`pytest-mock`) so the suite runs without live API keys or cost |
| Graph tests | Full `StateGraph` run against a fixture set of mocked search results, asserting the final answer cites the expected sources |
| Concurrency tests | `/chat/batch` tested with N simulated concurrent prompts to confirm isolation (no cross\-session bleed) and semaphore behavior |
| Manual/demo QA | A short scripted set of real prompts (with live keys) run before each milestone review, logged in LangSmith for inspection |

## 13\. Deployment Plan

- **Local development:** `docker-compose up` starts the FastAPI backend, Postgres, Redis, and the Streamlit UI together; Chroma runs embedded inside the backend process.
- **Containerization:** a single `Dockerfile` for the backend (multi\-stage build to keep the image small), a separate lightweight image for the Streamlit UI.
- **Cloud deployment (post\-internship\-demo option):** any container host (Render, Railway, Fly.io, or a cloud VM) for the backend \+ a managed Postgres and Redis instance; no GPU or special infrastructure is required since all ML inference is via hosted APIs (Gemini, Tavily), not self\-hosted models.

## 14\. Proposed Project Structure

```
websearch-rag/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI app & routes
│   │   ├── config.py              # pydantic-settings
│   │   ├── schemas.py             # Pydantic request/response models
│   │   ├── graph/
│   │   │   ├── state.py           # GraphState definition
│   │   │   ├── nodes.py           # one function per pipeline stage
│   │   │   └── pipeline.py        # StateGraph wiring + checkpointer
│   │   ├── services/
│   │   │   ├── keyword_extraction.py
│   │   │   ├── search_service.py      # Tavily wrapper
│   │   │   ├── ranking_service.py     # BM25 keyword scoring
│   │   │   ├── embedding_service.py   # Chroma + Gemini embeddings
│   │   │   └── llm_service.py         # Gemini chat wrapper
│   │   ├── memory/
│   │   │   ├── checkpointer.py    # LangGraph checkpointer setup
│   │   │   └── chat_log.py        # sessions/messages/citations (SQLAlchemy)
│   │   └── core/
│   │       ├── concurrency.py     # semaphores, batch runner
│   │       └── cache.py           # Redis cache helpers
│   ├── tests/
│   └── requirements.txt
├── frontend/
│   └── streamlit_app.py
├── docker-compose.yml
├── .env.example
└── README.md
```

## 15\. Development Roadmap

| Phase | Duration | Deliverable |
| --- | --- | --- |
| 1 — Foundations | Week 1 | Project scaffold, config, Gemini \+ Tavily connectivity smoke\-tested, LangSmith tracing wired up |
| 2 — Core pipeline | Week 2 | Keyword extraction → search → ranking → chunk/embed → retrieve → generate working end\-to\-end for a single prompt, citations correct |
| 3 — Conversational memory | Week 3 | Session/thread handling, LangGraph checkpointer, query contextualization for follow\-ups, chat log schema \+ `/sessions/{id}/history` |
| 4 — Concurrency & API hardening | Week 4 | `/chat/batch`, semaphore\-bounded concurrency, Redis caching/rate limiting, retry/backoff, tests |
| 5 — UI, packaging & polish | Week 5 | Streamlit chat UI, Docker Compose, README, final LangSmith trace review, demo prep |

## 16\. Evaluation / Success Criteria

- **Correctness:** answers are grounded only in retrieved content; every factual claim carries a valid, resolvable citation.
- **Conversational continuity:** a follow\-up question is correctly resolved using chat history without the user having to repeat context.
- **Freshness:** answers reflect current web results, not stale training data, for time\-sensitive prompts.
- **Concurrency:** a batch of N simultaneous prompts completes without cross\-contamination between sessions and within the configured latency budget.
- **Observability:** every run is inspectable end\-to\-end in LangSmith (inputs, retrieved chunks, tokens, latency per node).

## 17\. Risks & Mitigations

| Risk | Mitigation |
| --- | --- |
| Search/LLM API rate limits under concurrent load | Semaphore\-bounded concurrency \+ Redis caching of repeated searches \+ `tenacity` retry/backoff |
| Low\-quality/irrelevant search results skew the answer | Keyword\-based filtering before embedding; relevance threshold drops weak results; citations let the user verify sources |
| API cost growth with traffic | Cache hot queries in Redis; use `gemini-2.5-flash` by default and reserve `-pro` for escalation; drop low\-relevance results before the (costlier) embedding step |
| Chat history growing unbounded (token/context cost) | `trim_messages` windowing now; conversation summarization as a phase\-2 upgrade |
| One user's session data leaking into another's answer | Per\-turn namespaced Chroma collections; all state keyed by `session_id`/`thread_id` |

## 18\. Future Enhancements

- Long\-term cross\-session memory via LangGraph `Store` with semantic recall of user preferences/history.
- Conversation summarization for very long sessions.
- Multi\-modal input (PDF/image uploads alongside web search).
- Swap\-in of a task queue (Celery/RQ) if traffic moves beyond synchronous request/response latency budgets.
- A/B testing different embedding models or rerankers (e.g., a cross\-encoder re\-ranking stage after step 7) to improve retrieval precision further.
