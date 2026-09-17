# Conversational Web-Grounded RAG Assistant

*Detailed Project Report (DPR) · GenAI Internship Project · Built with Claude Code · Originally authored September 2026 · Updated September 2026 (v2 — post-UI, pre-production-hardening)*

> **Revision note (v2):** This revision reflects two real changes to the original plan: (1) the frontend was pivoted from a Streamlit demo to a custom React app, because the UI was fully designed in Google Stitch and Streamlit cannot render that design; and (2) a final "production hardening" phase was added to close real gaps found once the frontend was wired to the backend, and to raise answer quality to an explicit, measurable bar. See §15 for exact current status.

## Executive Summary

This project builds a **conversational, web-grounded question-answering system** — a Gemini-style assistant that, for any user prompt, extracts keywords, performs live web search, retrieves and ranks the most relevant results, chunks and embeds their content, retrieves the most relevant passages, and generates a grounded answer with explicit source citations. Unlike a static RAG system over a fixed document set, retrieval here happens **live against the open web on every query**, which is the core technical challenge and the main evaluation focus of this project.

Two capabilities are treated as first-class requirements rather than add-ons: **multi-request concurrency** (many prompts, each with their own keywords, processed in parallel without one slow request blocking another) and **conversational memory** (the assistant remembers prior turns in a session and can answer follow-up questions like "what about its competitors?" using that history).

The system is built on **LangChain + LangGraph** for orchestration, **LangSmith** for observability/tracing, **Google Gemini** for reasoning, embeddings and answer synthesis, **Tavily** for web search, and **Chroma** as the vector store. The frontend is a **custom React application**, built from a UI fully designed in **Google Stitch** (AI UI design tool) rather than a Streamlit placeholder, since the product requires a real two-panel chat interface with citation interactions, dark mode, and mobile responsiveness that Streamlit cannot produce.

## 1. Objective & Scope

**Primary objective:** Deliver a production-ready backend service and a matching custom frontend that takes a natural-language prompt, searches the live web, grounds its answer in the top matching results, and returns a detailed, cited answer — while supporting multi-turn conversations and concurrent multi-user traffic.

**In scope**

- Single-turn and multi-turn (chat history aware) question answering.
- Live web search grounding (not a static/offline knowledge base).
- Keyword extraction from the prompt and keyword-driven relevance scoring of search results.
- Chunking, embedding, and vector retrieval over the *content fetched at query time*.
- Citation of every claim back to a source URL.
- **Detailed, keyword-comprehensive answers** — not brief summaries — with a measurable quality bar (§16).
- **Display of the top search results actually consulted** (up to 10, with name + link), not only the ones cited in the final answer.
- Concurrent handling of multiple prompts/sessions.
- Tracing/observability via LangSmith.
- A production-style deployment: one-command Docker Compose packaging, no unresolved placeholder gaps between frontend and backend.

**Out of scope (v1)**

- Multi-modal input (images, PDFs uploaded by the user) — noted as a future enhancement.
- Fine-tuning any model — the project is orchestration- and retrieval-focused, not model training.
- Enterprise SSO/auth — a simple API-key or session-token scheme is assumed sufficient for an internship deliverable.

## 2. Problem Statement

General-purpose LLMs answer from frozen training data and cannot reliably discuss recent events, prices, releases, or anything post-dating their knowledge cutoff. Pointing an LLM at raw search results also does not solve this well on its own: the top 10 results are noisy, only partially relevant, and too large to paste directly into a prompt. The system therefore needs a **retrieval layer between search and generation** — one that filters results down to the passages that actually match the user's intent (via keyword scoring and semantic similarity) before the LLM ever sees them. This is what separates a "search-then-summarize" toy from an industry-style **Retrieval-Augmented Generation (RAG)** pipeline, and it is the reason the project centers on LangChain/LangGraph rather than a single prompt-and-search script.

A second problem surfaced only once real answers were reviewed: grounding alone is not sufficient if the resulting answer is too terse to be useful. The generation step must be explicitly held to a standard of *comprehensive, keyword-matched detail*, not just factual grounding — see §5 and §16.

## 3. High-Level Architecture

The system is a **LangGraph state machine** invoked once per user turn. Each node is a discrete, independently testable step; state flows through all of them and accumulates the final answer plus its citations.

| # | Stage | What happens | Key technology |
|---|---|---|---|
| 1 | **Session intake** | Incoming prompt is attached to a `session_id` (new or existing); prior turns are loaded from persisted chat history. | FastAPI, LangGraph checkpointer |
| 2 | **Query contextualization** | If the prompt depends on prior turns ("what about *its* revenue?"), an LLM call rewrites it into a standalone query using recent chat history. Skipped for self-contained prompts. | Gemini (`gemini-3.6-flash`) |
| 3 | **Keyword extraction** | The standalone query is reduced to its key terms/phrases. | YAKE |
| 4 | **Web search** | The keyword-enriched query is sent to a search API; top 10 results (title, URL, snippet, full content) are fetched. | Tavily Search API |
| 5 | **Keyword-based ranking/filtering** | Each of the 10 results is scored against the extracted keywords (weighted term-overlap); low-relevance results are dropped, the rest are ordered. **The full ranked top-10 list is retained and returned to the client**, not discarded after filtering — see §9. | BM25 (`rank-bm25`) |
| 6 | **Chunk + embed** | Surviving result content is truncated per-source and split into overlapping chunks (capped by a total-chunk ceiling), then embedded in batches. | LangChain text splitters, Gemini Embeddings |
| 7 | **Vector store + retrieve** | Chunks are written to a per-turn Chroma collection; a similarity search against the (contextualized) query pulls the top-k most relevant chunks. | Chroma |
| 8 | **Answer generation** | Gemini synthesizes a **detailed, keyword-comprehensive** answer strictly from the retrieved chunks (+ recent chat history for tone/continuity), citing sources inline. Terse, one-paragraph answers are treated as a defect, not a feature. | Gemini (`gemini-3.6-flash`) |
| 9 | **Citation assembly** | Chunk-level source metadata (URL, title) is mapped to the citation markers in the answer and returned as a structured reference list, **alongside** the full top-10 search-result list from step 5. | Custom post-processing |
| 10 | **Persist turn** | The user message, assistant answer, and references are appended to the session's chat history store. | SQLite + LangGraph checkpointer |

All nine processing nodes (2–9) are wrapped in a single **LangGraph `StateGraph`**, which is what makes step 4 (concurrency) and the chat-history behavior in steps 1–2 straightforward rather than bolted on.

## 4. Conversational Memory & Chat History Design

This is a first-class part of the architecture, not a bonus feature, because it changes step 2 (query contextualization) and step 8 (generation) directly.

### 4.1 Two layers of memory

**Short-term (thread/session) memory** — the conversation state for one chat session (its message list). This is handled natively by **LangGraph's checkpointer** mechanism: the graph is compiled with a checkpointer, and every `invoke()` call is scoped to a `thread_id` (= our `session_id`). The checkpointer automatically persists and reloads the full message state for that thread, so "remembering the previous prompt" requires no custom code — it's a built-in LangGraph capability.

- **Current implementation:** `SqliteSaver` (via `langgraph-checkpoint-sqlite`) — durable across restarts, sufficient for the internship deliverable's scale (single backend instance).
- **Documented stub, not implemented:** a `PostgresSaver` code path exists and deliberately raises `NotImplementedError` with a clear message — accepted as a known, intentional deviation for this deliverable rather than built out, since a single-instance SQLite-backed deployment meets the actual requirement. Noted here so the gap is a decision, not an oversight.
- A serializer (`JsonPlusSerializer` with an explicit `allowed_msgpack_modules` allowlist) is used rather than the default, closing a real deserialization-attack surface that LangGraph otherwise warns about for custom checkpointed types (`SearchResult`, `RetrievedChunk`, `Citation`).

**Long-term (cross-session) memory** *(optional, phase 2)* — facts that should persist for a user across *different* conversations. Still not required for this deliverable; unchanged from v1 of this document.

### 4.2 Query contextualization (making follow-ups work)

A raw follow-up like "what about its main rival?" cannot be usefully keyword-extracted or web-searched on its own — "its" and "rival" are meaningless without context. Before keyword extraction, a small LLM node inspects the last few turns (trimmed via LangChain's `trim_messages` to stay within a token budget) and rewrites the prompt into a standalone question when needed. This node is skipped entirely when there is no prior history, avoiding an unnecessary LLM call on the first turn of a session. Implemented and verified working live, including in the deployed frontend.

### 4.3 Storage schema (application-level chat log)

Unchanged from v1 — `sessions`, `messages`, `citations` tables via SQLAlchemy, doubling as the data the frontend reads to render chat history, independent of LangGraph internals. **Gap found during frontend integration:** there was no endpoint to *list* sessions for the sidebar — only to fetch one known session's history. This is being closed in the current phase (§15, item 4a) with a real `GET /sessions` endpoint, replacing a temporary client-side workaround.

### 4.4 History window & cost control

Unchanged from v1 — only the last *N* turns or a token budget is passed into the contextualization and generation prompts via `trim_messages`.

## 5. Component-by-Component Design Notes

**Keyword extraction (step 3).** YAKE (`yake` package), unchanged from v1.

**Web search (step 4).** Tavily, `max_results=10`, `search_depth="advanced"`, `include_raw_content="markdown"` — unchanged from v1.

**Keyword-based ranking/filtering (step 5).** BM25 (`rank-bm25`) scoring against extracted keywords — unchanged in method from v1, but **the full ranked list of 10 results is now retained through the whole pipeline and exposed in the API response**, not discarded once the lower-relevance results are filtered out of the embedding step. This is what powers the "sources consulted" display requirement (§9).

**Chunking & embedding safeguards (step 6–7) — real production fix, not in the original v1 plan.** During build-out, a single oversized web page (a 293,000-character Wikipedia article) alone produced 1,015 chunks from one query, exceeding the free-tier embedding quota (100 requests/minute) in a single request. Fixed with three concrete controls, now part of the design rather than an afterthought:

1. **Per-source truncation** — each fetched source's content is capped (`EMBEDDING_MAX_SOURCE_CHARS`, ~4,000 characters) before chunking.
2. **Total chunk ceiling** — a hard cap (`EMBEDDING_MAX_TOTAL_CHUNKS`, ~50) across all sources for one query, with BM25-based selection of the most relevant chunks when the cap would otherwise be exceeded (round-robin fallback if no keywords are available).
3. **Batched embedding calls** — confirmed (not re-implemented) that `GoogleGenerativeAIEmbeddings` already batches up to ~100 texts per request, so the two caps above collapse typical usage to a single embedding call per query.

Chunking itself remains LangChain's `RecursiveCharacterTextSplitter`, ~650 characters per chunk with ~100-character overlap.

**Embedding model.** `gemini-embedding-001` via `GoogleGenerativeAIEmbeddings` (Google's quota dashboard labels the same model `gemini-embedding-1.0` — same model, cosmetic naming difference to be aware of when checking usage limits).

**Vector store (step 7).** Chroma, run embedded, with a fresh, namespaced collection per turn. **Naming deviation from v1:** the plan originally specified `f"{session_id}:{turn_id}"`; Chroma's collection-name validator rejects colons, so the actual naming is `f"{session_id}-{turn_id}"` (hyphen). Documented here as an approved, discovered-in-build deviation. Collections are explicitly deleted (`finally: vector_store.delete_collection()`) after each turn completes.

**Answer generation (step 8) — quality bar added, not in v1.** `ChatGoogleGenerativeAI` (`gemini-3.6-flash` — see model-availability note below) is prompted with the retrieved chunks, trimmed chat history, and instructions to answer only from the provided chunks with `[n]` citations, via a structured-output schema (`AnswerWithCitations` Pydantic model). **New in this revision:** the generation prompt explicitly requires the answer to be *comprehensive and detailed*, substantively addressing the keywords extracted from the user's prompt rather than a brief summary, while still only asserting claims the retrieved chunks actually support. Quality is checked against a fixed evaluation set, not just spot-checked (§16).

**Model-availability note.** `gemini-2.5-flash` (the model originally specified in v1) returned 404 ("no longer available to new callers") during build-out — a genuine model retirement, not a bug. The project now uses `gemini-3.6-flash` throughout for generation and contextualization.

**Orchestration (LangGraph).** Unchanged in design from v1 — a single `StateGraph` with the `GraphState` TypedDict carrying the prompt, standalone query, keywords, raw/filtered search results, chunks, retrieved chunks, chat history, and final answer.

**Observability (LangSmith).** Unchanged from v1 — automatic tracing via `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`.

**Frontend (major change from v1).** The UI was designed screen-by-screen in **Google Stitch** (project ID `17198392404648522568`) — six approved states: active conversation, empty new chat, loading/streaming, error state, dark mode, and mobile/responsive — using one consistent design system (indigo accent, Plus Jakarta Sans/Inter/JetBrains Mono, rounded components). Design review enforced a standing rule (**spec-only elements — no unsolicited icons, badges, or toggles beyond what the product actually needs**) after the first draft introduced nine unrequested UI elements, and a second, code-level audit caught eleven more that a visual-only review had missed. Built out as a **React 18 + Vite + Tailwind CSS** application (not Streamlit — see Revision Note above), using the Stitch-generated markup/design tokens as the real source rather than being manually re-approximated.

## 6. Technology Stack

| Layer | Library / Service | Role |
|---|---|---|
| Orchestration | `langchain`, `langgraph` | Pipeline definition, state management, chat-history-aware graph execution |
| LLM (reasoning + generation) | `langchain-google-genai` → Gemini (`gemini-3.6-flash`) | Query contextualization, final answer synthesis |
| Embeddings | `langchain-google-genai` → `gemini-embedding-001` | Vectorizing chunks and queries |
| Web search | `langchain-tavily` (Tavily Search API) | Live top-10 web results with full content |
| Keyword extraction | `yake` | Extracting key terms from prompts |
| Result ranking | `rank-bm25` | Scoring the 10 results against keywords; also used for chunk-selection when over the chunk ceiling |
| Vector store | `chromadb` (via `langchain-chroma`) | Storing/retrieving embedded chunks, per-turn ephemeral collections |
| Chat history persistence | `langgraph-checkpoint-sqlite` (Postgres path documented as an intentional stub) | Short-term/session memory |
| Application data | SQLite, `SQLAlchemy` | Sessions, messages, citations log |
| Caching / rate limiting | `redis`, `redis-py` | Search-result cache (TTL); sliding-window-log rate limiter (Redis sorted sets) |
| Backend API | `FastAPI`, `uvicorn` | Async HTTP service, request validation |
| Config & secrets | `pydantic-settings`, `python-dotenv` | Environment-based configuration |
| Retries/backoff | `tenacity` | Resilient external API calls, parsing real `retryDelay` from Gemini's 429 responses |
| Observability | `LangSmith` (`langsmith` SDK, auto-instrumented) | Tracing, latency, token/cost monitoring |
| **Frontend** | **React 18, Vite, Tailwind CSS** — design sourced from Google Stitch | Full custom chat UI (replaces the originally planned Streamlit demo) |
| UI design tool | Google Stitch (MCP-connected) | AI-generated, human-reviewed UI design system and 6 approved screens |
| Testing | `pytest`, `pytest-asyncio`, `pytest-mock` | Unit/integration tests with mocked external APIs |
| Containerization | `Docker`, `docker-compose` | Reproducible local + deployment environment — **being finalized into a genuine one-command stack in the current phase** |

## 7. External APIs & Credentials Required

Unchanged from v1: Google AI Studio (Gemini) for generation + embeddings, Tavily for web search, LangSmith for tracing, all supplied via environment variables, never hard-coded. One real-world note: initial Gemini API access was blocked at the Google-account level (`403 PERMISSION_DENIED`) on an institutional account; resolved by using a personal Google account — documented here in case it recurs.

## 8. Data Storage Architecture

Unchanged in structure from v1. The vector store remains intentionally short-lived (per-turn), not a persistent knowledge base, consistent with the "search the live web every time" brief.

## 9. API Design

| Endpoint | Method | Purpose |
|---|---|---|
| `/chat` | `POST` | Single prompt: `{session_id?, message}` → creates/continues a session, runs the graph, returns `{answer, citations, sources_consulted, session_id}`. **`sources_consulted` is new in this revision** — the full ranked top-10 search-result list (title, url) from step 5, not only the ones cited in the answer. |
| `/chat/batch` | `POST` | Multiple prompts in one call, run concurrently, one result per request in the same order. |
| `/sessions` | `GET` | **New endpoint, being added in the current phase.** Lists all sessions (id, title, last-updated) so the frontend sidebar reflects real backend state instead of a client-side workaround. |
| `/sessions/{session_id}/history` | `GET` | Full chat history (messages + citations) for a session, for the UI. |
| `/sessions/{session_id}` | `DELETE` | Clears a session's history/state. |
| `/health` | `GET` | Liveness/readiness check. |
| *(planned)* streaming/progress channel | SSE or WebSocket | **Being added in the current phase** so the frontend's "Searching the web… / Reading top results… / Generating answer…" indicator reflects real pipeline state instead of a timed client-side approximation. |

Interactive API documentation is generated automatically by FastAPI (`/docs`, OpenAPI schema).

## 10. Concurrency, Traffic Handling & Scalability

Design unchanged from v1, and now implemented and tested rather than only planned:

1. **Within a request:** FastAPI is fully async; verified via live concurrent-request testing.
2. **Batch requests:** `/chat/batch` fans out with `asyncio.gather`, bounded by an `asyncio.Semaphore` (`BATCH_CONCURRENCY_LIMIT`, default 5). A real thread-safety bug (a race in `chromadb.EphemeralClient()` initialization under concurrent load) was found by this testing and fixed with an explicit lock.
3. **Rate limiting & retries:** a Redis-backed sliding-window-log limiter (not a simple token bucket — chosen because observed Gemini `retryDelay` values are continuously variable, not fixed-tick) plus `tenacity`-based retry that parses the real `retryDelay` from Gemini's structured 429 error.
4. **Across processes/machines:** the service remains stateless-by-design (durable state in SQLite/Redis, not process memory), so horizontal scaling remains a deployment-time decision, not an architecture change.

## 11. Security & Configuration Management

Unchanged from v1, with one addition: the LangGraph checkpointer's serializer now uses an explicit `allowed_msgpack_modules` allowlist rather than the permissive default, closing a real deserialization-attack surface for custom checkpointed types (§4.1).

## 12. Testing Strategy

| Layer | Approach |
|---|---|
| Unit tests | Keyword extraction, ranking/scoring, chunking — pure functions, no network calls |
| Integration tests | Each graph node tested with **mocked** Tavily/Gemini responses so the suite runs without live API keys or cost |
| Graph tests | Full `StateGraph` run against a fixture set of mocked search results, asserting the final answer cites the expected sources |
| Concurrency tests | `/chat/batch` and direct concurrent-request tests, confirming isolation and semaphore behavior — this is what caught the Chroma thread-safety bug |
| **Answer-quality evaluation (new in this revision)** | A fixed set of 10–15 real test prompts run against the live pipeline, scored for (a) keyword/topic coverage of the generated answer against the prompt's extracted keywords, and (b) citation validity (every cited claim traceable to a real retrieved chunk). **Target: ≥85% on both.** This is a concrete, checkable stand-in for "accuracy," since a generative system has no single ground-truth accuracy number — see §16. |
| Manual/demo QA | At least one genuine live (non-mocked) run per phase, captured verbatim, before sign-off — no fabricated results when live evidence isn't available |

## 13. Deployment Plan

- **Local development:** `docker-compose up` starts the FastAPI backend, Redis, and the **React frontend** (build replaces the originally planned Streamlit container) together; Chroma and SQLite run embedded inside the backend process.
- **Containerization:** a `Dockerfile` for the backend, a separate build for the React frontend (static build served via a lightweight web server or Vite preview, TBD in current phase).
- **Current status:** `docker-compose.yml` exists as a stub and is being finalized into a genuinely working one-command stack in this phase (§15).
- **Cloud deployment (post-internship-demo option):** unchanged from v1 — any container host, no GPU/self-hosted models required.

## 14. Proposed Project Structure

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
│   │   │   ├── search_service.py       # Tavily wrapper + cache
│   │   │   ├── ranking_service.py      # BM25 keyword scoring
│   │   │   ├── embedding_service.py    # chunking + Chroma + Gemini embeddings
│   │   │   ├── contextualization_service.py
│   │   │   ├── llm_service.py          # answer generation
│   │   │   ├── llm_client.py           # shared structured-output LLM builder
│   │   │   └── text_utils.py
│   │   ├── memory/
│   │   │   ├── checkpointer.py    # LangGraph checkpointer setup (SQLite; Postgres stub)
│   │   │   └── chat_log.py        # sessions/messages/citations (SQLAlchemy)
│   │   └── core/
│   │       ├── concurrency.py     # semaphores, batch runner
│   │       ├── cache.py           # Redis cache helpers
│   │       ├── rate_limiter.py    # Redis sliding-window limiter
│   │       └── retry.py           # tenacity policy + retryDelay parsing
│   ├── tests/
│   └── requirements.txt
├── frontend/                       # React 18 + Vite + Tailwind (replaces streamlit_app.py)
│   ├── src/
│   │   ├── components/             # Sidebar, TopBar, Message, Sources, LoadingMessage,
│   │   │                           # ErrorMessage, InputBar — one per approved Stitch screen element
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── index.html
│   └── package.json
├── docker-compose.yml
├── .env.example
├── DPR.md
└── README.md
```

## 15. Development Roadmap & Current Status

**This is the section to check for "what phase are we on."**

| Phase | Deliverable | Status |
|---|---|---|
| 1 — Foundations | Project scaffold, config, Gemini + Tavily connectivity, LangSmith tracing | ✅ Complete |
| 2 — Core pipeline | Search → rank → chunk/embed → retrieve → generate working end-to-end, citations correct | ✅ Complete |
| 3 — Conversational memory | Session/thread handling, LangGraph checkpointer, query contextualization, chat log + history endpoint | ✅ Complete |
| 4 — Concurrency & API hardening | `/chat/batch`, semaphore-bounded concurrency, Redis caching/rate limiting, retry/backoff, tests | ✅ Complete |
| 5 — UI design | Full 6-screen UI designed and approved in Google Stitch, spec-only design rule enforced | ✅ Complete |
| 6 — Frontend implementation | React app built from the approved Stitch design, wired to backend endpoints | 🟡 Built, with known issues open (see below) |
| **7 — Production hardening (current phase)** | Close all real gaps found during frontend integration and bring the whole project to a genuine production-ready state | 🔵 **In progress — this is the current phase** |

**Open items being closed in Phase 7, tracked individually:**

1. Two UI defects in the citation source cards (low-contrast domain text; wrong pill shape for two-line cards).
2. Answer quality: rewrite generation logic for detailed, keyword-comprehensive answers; build and pass the ≥85% keyword-coverage/citation-validity evaluation harness (§12, §16).
3. Add the "sources consulted" display (top 10 ranked results, not just cited ones) end-to-end — backend schema + frontend UI.
4. Close three real backend gaps found during frontend integration: (a) missing `GET /sessions` endpoint, (b) no real streaming/progress channel (currently a client-side timed simulation), (c) an orphaned empty-session-row bug when `/chat` fails after session creation but before generation.
5. Finish `docker-compose.yml` into a genuine one-command stack and verify it from a clean state.
6. A live end-to-end test of the real frontend against the real backend with real API keys (not mocked).
7. A LangSmith trace review of that live test.
8. Close out remaining placeholders: confirm `GENERATION_QUOTA_PER_MINUTE`, reconfirm the Postgres-checkpointer-stub decision still stands.

## 16. Evaluation / Success Criteria

- **Correctness:** answers are grounded only in retrieved content; every factual claim carries a valid, resolvable citation.
- **Answer quality/detail (new, explicit bar):** answers are comprehensive and address the keywords extracted from the prompt, not brief summaries — measured against a fixed test-prompt set for keyword/topic coverage and citation validity, **target ≥85% on both**. This is the project's concrete definition of "accuracy" for a generative system, since there is no single ground-truth number otherwise.
- **Transparency of sources:** the top search results actually consulted (up to 10) are visible to the user with name and link, not only the ones the model chose to cite.
- **Conversational continuity:** a follow-up question is correctly resolved using chat history without the user having to repeat context.
- **Freshness:** answers reflect current web results, not stale training data, for time-sensitive prompts.
- **Concurrency:** a batch of N simultaneous prompts completes without cross-contamination between sessions and within the configured latency budget.
- **Observability:** every run is inspectable end-to-end in LangSmith.
- **Production readiness:** the whole stack starts with one command (`docker-compose up`) from a clean checkout, with no known open defects and no mocked components in the live path.

## 17. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Search/LLM API rate limits under concurrent load | Semaphore-bounded concurrency + Redis caching + sliding-window rate limiter + `tenacity` retry parsing real `retryDelay` |
| Low-quality/irrelevant search results skew the answer | Keyword-based BM25 filtering before embedding; citations let the user verify sources; full top-10 list now shown for transparency |
| API cost/quota growth with traffic | Per-source truncation + total chunk ceiling before embedding (found necessary after a real quota-exceeding incident); Redis caching of repeated searches |
| Chat history growing unbounded (token/context cost) | `trim_messages` windowing; conversation summarization noted as a future upgrade |
| One user's session data leaking into another's answer | Per-turn namespaced Chroma collections; all state keyed by `session_id`/`thread_id`; verified via concurrency testing (this is what caught the Chroma thread-safety bug) |
| **AI design/build tools quietly adding unrequested scope** (new risk, observed in practice) | Standing "spec-only elements" rule for all UI work, enforced via code-level audits, not just visual review — caught 20 unrequested elements across two rounds before this revision |
| **"Detailed answer" requirement conflicting with grounding discipline** (new risk) | Generation prompt explicitly requires both detail *and* that every claim stay traceable to retrieved chunks — evaluated together, not traded off against each other |

## 18. Future Enhancements

Unchanged from v1: long-term cross-session memory, conversation summarization for long sessions, multi-modal input, a task-queue layer for very high traffic, and reranker/embedding-model A/B testing. (Real-time streaming and the top-10-sources display, originally future ideas, have been pulled into Phase 7 above as current-phase work rather than left as future enhancements.)
