# Conversational Web-Grounded RAG Assistant

*Detailed Project Report (DPR) · GenAI Internship Project · Built with Claude Code · Originally authored September 2026 · Updated September 2026 (v5 — finalizes multi-modal ingestion architecture, documents rejected alternatives, no guardrails work of any kind in scope)*

> **Revision note (v5):** This revision finalizes the multi-modal (PDF/image) ingestion design that v3 (§20) left as an unscoped future item, and formally records design paths that were evaluated in detail and deliberately **not** adopted, with the reasoning — a master/supervisor-agent orchestration layer, and **all** LLM guardrails work, including narrower forms of it (prompt-injection delimiting included). Documenting rejected approaches, not just accepted ones, is treated here as part of the DPR, not an omission — see new §21. Multi-modal input moves from "out of scope" (v1–v3) to **in scope**, using a Docling-first, ColPali-fallback hybrid routed through the existing `StateGraph` (no new orchestration framework). **Guardrails of any scope — full framework or a narrower targeted mitigation — are explicitly out of scope for this revision; §21.3 records that this was a deliberate decision, not an oversight.** All other sections carry forward from v3/v4 unless noted below.

## Executive Summary

This project builds a **conversational, web-grounded question-answering system** — a Gemini-style assistant that, for any user prompt, extracts keywords, performs live web search, retrieves and ranks the most relevant results, chunks and embeds their content, retrieves the most relevant passages, and generates a grounded answer with explicit source citations. Unlike a static RAG system over a fixed document set, retrieval here happens **live against the open web on every query**, which is the core technical challenge and the main evaluation focus of this project.

Two capabilities are treated as first-class requirements rather than add-ons: **multi-request concurrency** and **conversational memory**. The system is built on **LangChain + LangGraph** for orchestration, **LangSmith** for observability, **Google Gemini (pooled, 2 keys) + Groq + OpenRouter + Hugging Face** behind a **LiteLLM Router** for reasoning and generation, **Tavily** for web search, and **Chroma** as the vector store. The frontend is a **custom React application** built from a Google Stitch design.

**New in v4:** uploaded PDFs/images are handled by a **Docling-first, ColPali-fallback** hybrid — both implemented as ordinary conditional nodes inside the *same* `StateGraph` already powering the text pipeline, not a separate agent framework.

## 1. Objective & Scope

**Primary objective:** Deliver a production-ready backend service and matching frontend that takes a natural-language prompt (optionally with an attached PDF or image), searches the live web and/or the attached document, grounds its answer in the top matching results, and returns a detailed, cited answer — supporting multi-turn conversations, concurrent traffic, and resilience against any single LLM provider's rate limits or downtime.

**In scope**

- Single-turn and multi-turn (chat history aware) question answering.
- Live web search grounding.
- Keyword extraction and keyword-driven relevance scoring of search results.
- Chunking, embedding, and vector retrieval over content fetched at query time.
- Citation of every claim back to a source URL.
- Detailed, keyword-comprehensive answers with a measurable quality bar (§18).
- Display of the top search results actually consulted (up to 10).
- Concurrent handling of multiple prompts/sessions.
- Tracing/observability via LangSmith.
- A production-style, one-command Docker Compose deployment.
- Multi-provider LLM resilience: generation/contextualization survives any single provider being rate-limited or down (§6).
- **New in v4/v5 — multi-modal input:** a user-attached PDF or image is parsed and answered from, using Docling for text-extractable documents and a local ColPali/ColQwen visual-retrieval fallback (paired with a vision-capable LLM) for scanned/chart-heavy documents. Full detail in §20.

**Out of scope (deliberate, with reasoning — see §21 for full detail on the largest rejected additions)**

- **A master/supervisor-agent orchestration layer** (e.g. `langgraph-supervisor`) wrapping the existing pipeline. Evaluated in detail and rejected: the `StateGraph` already dispatches to specialized nodes via conditional edges, which is functionally identical to what a supervisor agent provides, without adding a second orchestration layer, a new dependency, or non-deterministic LLM-based routing where a plain boolean check suffices. See §21.1.
- **LLM guardrails of any kind** — a full framework (e.g. NeMo Guardrails, Guardrails AI) with content moderation/topic restriction/PII scrubbing, **and** any narrower/targeted guardrail such as prompt-injection delimiting. Explicit product decision: no guardrails work in this revision, full stop. See §21.3.
- **Always-on cloud GPU hosting** for ColPali/ColQwen. Evaluated and rejected on cost grounds (~$100–250/month for continuous hosting, incompatible with the project's all-free-tier budget); local on-demand inference via Apple Silicon MPS is used instead, matching the "PDF/image upload only sometimes" traffic pattern. See §20.4 and §21.2.
- Fine-tuning any model.
- Enterprise SSO/auth.

## 2. Problem Statement

Unchanged from v3: general-purpose LLMs cannot reliably discuss recent or post-cutoff information, and raw search results are too noisy and voluminous to hand an LLM directly — hence the retrieval layer at the core of this project. Two further problems motivated this revision specifically: (a) depending on a single Gemini key is a single point of failure under concurrent traffic (addressed by §6), and (b) restricting the assistant to plain-text web content leaves a real, common class of user need — "read this PDF/image and answer from it" — entirely unaddressed (addressed by §20).

## 3. High-Level Architecture

| # | Stage | What happens | Key technology |
|---|---|---|---|
| 1 | **Session intake** | Prompt attached to a `session_id`; prior turns loaded from persisted chat history. **New: also checks for an attached file.** | FastAPI, LangGraph checkpointer |
| 1a | **Attachment routing** *(new)* | Conditional edge: no attachment → continue to step 2 (text pipeline); attachment present → route to `docling_extract` node (§20). | LangGraph conditional edge |
| 2 | **Query contextualization** | Rewrites follow-up prompts into standalone queries using recent history. Routed through the LLM gateway (§6). | LLM Gateway → Gemini (tier `smart`) |
| 3 | **Keyword extraction** | Standalone query reduced to key terms/phrases. | YAKE |
| 4 | **Web search** | Top 10 results (title, URL, snippet, full content) fetched. | Tavily Search API |
| 5 | **Keyword-based ranking/filtering** | Results scored against extracted keywords; full ranked top-10 retained and returned to the client. | BM25 (`rank-bm25`) |
| 6 | **Chunk + embed** | Truncated, capped, batch-embedded. Also the reconvergence point for text extracted via Docling (§20). | LangChain text splitters, Gemini Embeddings |
| 7 | **Vector store + retrieve** | Per-turn Chroma collection, similarity search. | Chroma |
| 8 | **Answer generation** | LLM gateway (§6) synthesizes a detailed, cited answer. | LLM Gateway |
| 9 | **Citation assembly** | Chunk-level source metadata mapped to citation markers; returned alongside the top-10 list. | Custom post-processing |
| 10 | **Persist turn** | User message, answer, references, and **which provider/model answered** appended to chat history. | SQLite + LangGraph checkpointer |

All of the above — including the new attachment-routing branch — are nodes and conditional edges inside **one `StateGraph`**, per §21.1's finding that a second orchestration layer adds nothing here.

## 4. Conversational Memory & Chat History Design

Unchanged from v2/v3.

## 5. Component-by-Component Design Notes

Unchanged from v3. No prompt-injection delimiting or other guardrail logic is added in this revision — see §21.3 for why this was deliberately left out, not overlooked.

## 6. Multi-Provider LLM Gateway & Resilience Layer

Unchanged from v3 §6 — two Gemini keys, Groq, OpenRouter (`:free` models only), Hugging Face, optional GitHub Models, pooled behind a LiteLLM `Router` with rate/token-limit load balancing, prompt-complexity tiering, and project-keyword routing. Full design, diagram, and reference code retained from v3; see the standalone DPR_v3.md for the unabridged §6 if needed, reproduced here in summary:

- **Layer 1 (automatic):** `usage-based-routing-v2` load-balances within a tier by live rpm/tpm usage; `fallbacks` cascades `smart → fast → fallback` when a tier is exhausted.
- **Layer 2 (custom heuristic):** `score_complexity()` — prompt length, question count, connective words — prefers `smart` (Gemini) for harder prompts.
- **Layer 3 (custom, project-specific):** `KEYWORD_TIER_MAP` — comparison/analysis/citation language → `smart`; simple lookups → `fast`. Checked before the complexity score.
- Embeddings remain a direct Gemini call, not gateway-routed (§6.4 of v3).
- Open item carried forward: confirm LangSmith traces calls made through non-Gemini providers (§6.7 of v3) — not yet verified.

## 7. Technology Stack

| Layer | Library / Service | Role |
|---|---|---|
| Orchestration | `langchain`, `langgraph` | Pipeline definition, state management, conditional routing (text **and** multi-modal branches) |
| LLM Gateway | `litellm` (`Router`) | Multi-provider routing/failover — Gemini, Groq, OpenRouter, Hugging Face, optional GitHub Models |
| LLM (text generation) | Gemini (`gemini-3.6-flash`) × 2, Groq, OpenRouter (`:free`), Hugging Face, GitHub Models (optional) | Query contextualization, text answer synthesis |
| **Document parsing** *(new)* | `docling` | CPU-local structured text/table extraction from PDFs, PPTX, and other documents |
| **Visual retrieval** *(new)* | `colpali-engine` (ColPali / ColQwen), `torch==2.5.1` (pinned — MPS compatibility fix), Apple Silicon MPS | Late-interaction visual page-image retrieval for scanned/chart-heavy documents, run locally, on-demand |
| **Vision generation** *(new)* | An OpenRouter free vision-capable model (exact model ID checked at build time — free vision listings rotate) | Reads ColPali-retrieved page images, generates the answer for visual-path queries |
| Embeddings | `langchain-google-genai` → `gemini-embedding-001` | Vectorizing text chunks and queries — direct Gemini call |
| Web search | `langchain-tavily` (Tavily) | Live top-10 web results |
| Keyword extraction | `yake` | Extracting key terms |
| Result ranking | `rank-bm25` | Scoring results/chunks against keywords |
| Vector store | `chromadb` (`langchain-chroma`) | Per-turn ephemeral collections |
| Chat history persistence | `langgraph-checkpoint-sqlite` | Short-term/session memory |
| Application data | SQLite, `SQLAlchemy` | Sessions, messages, citations, `answered_by`, per-node pass/fail |
| Caching / rate limiting | `redis`, `redis-py` | Search-result cache; sliding-window rate limiter |
| Backend API | `FastAPI`, `uvicorn` | Async HTTP service, **now also accepts file uploads** |
| Config & secrets | `pydantic-settings`, `python-dotenv` | Environment-based configuration |
| Retries/backoff | `tenacity` | Resilient external API calls |
| Observability | `LangSmith` | Tracing — every node, including the new Docling/ColPali branches |
| Frontend | React 18, Vite, Tailwind CSS | Chat UI — **now needs a file-attach control, not yet designed in Stitch (open item, §16)** |
| Testing | `pytest`, `pytest-asyncio`, `pytest-mock` | Unit/integration/graph tests |
| Containerization | `Docker`, `docker-compose` | Reproducible environment |

**Explicitly not added** (§21): `langgraph-supervisor`, any guardrails framework (NeMo Guardrails / Guardrails AI), any cloud GPU hosting service.

## 8. External APIs & Credentials Required

Unchanged from v3 (Gemini ×2, Groq, OpenRouter, Hugging Face, GitHub Models optional, Tavily, LangSmith). **No new external credential is required for multi-modal support** — Docling and ColPali both run locally at no API cost; the vision-generation step reuses the existing OpenRouter key with a different (free, vision-capable) model ID.

## 9. Data Storage Architecture

Unchanged from v3, plus: the `messages` table also records which ingestion path handled a turn (`text` / `docling` / `colpali_vision`) alongside the existing `answered_by` provider field, so both dimensions are queryable independently in the evaluation harness (§18).

## 10. API Design

Unchanged from v3 (`/chat`, `/chat/batch`, `/sessions`, `/sessions/{id}/history`, `/sessions/{id}` DELETE, `/health`), plus:

| Endpoint | Method | Purpose |
|---|---|---|
| `/chat` *(extended)* | `POST` (multipart) | Now optionally accepts a file (`attachment`) alongside `{session_id?, message}`. Response adds `ingested_via: "text" \| "docling" \| "colpali_vision"`. |

## 11. Concurrency, Traffic Handling & Scalability

Unchanged from v3. One addition specific to this revision: the ColPali/MPS path runs locally and is **not** designed for concurrent multi-user throughput — it is appropriate for the "occasional attachment" usage pattern this project actually has (§20.4), not for high-volume simultaneous visual-document traffic. If usage patterns change, this is the point where the always-on-cloud-GPU tradeoff from §21.2 would need to be revisited, not assumed away.

## 12. Security & Configuration Management

Unchanged from v3. No guardrail or prompt-injection mitigation is added in this revision — see §21.3.

## 13. Testing Strategy

Unchanged from v3, plus:

| Layer | Approach |
|---|---|
| **Docling extraction tests** *(new)* | Fixture PDFs (clean text, scanned/image-only, mixed) asserting the quality-check threshold correctly routes each to the text path or the ColPali fallback |
| **ColPali retrieval tests** *(new)* | Mocked visual retrieval + vision-model response, asserting the graph correctly assembles a cited answer from page-image results |

## 14. Deployment Plan

Unchanged from v3.

## 15. Proposed Project Structure

```
websearch-rag/
├── backend/
│   ├── app/
│   │   ├── main.py                    # now accepts multipart file uploads
│   │   ├── config.py
│   │   ├── schemas.py                 # + ingested_via field
│   │   ├── graph/
│   │   │   ├── state.py               # + attachment, docling_quality fields
│   │   │   ├── nodes.py               # + docling_extract, colpali_retrieve, vision_generate
│   │   │   └── pipeline.py            # + conditional edges for attachment routing
│   │   ├── services/
│   │   │   ├── keyword_extraction.py
│   │   │   ├── search_service.py
│   │   │   ├── ranking_service.py
│   │   │   ├── embedding_service.py
│   │   │   ├── contextualization_service.py
│   │   │   ├── llm_service.py
│   │   │   ├── llm_client.py
│   │   │   ├── docling_service.py     # NEW — text/table extraction + quality check
│   │   │   ├── colpali_service.py     # NEW — local MPS visual retrieval
│   │   │   └── text_utils.py
│   │   ├── llm_gateway/
│   │   │   ├── router_config.py
│   │   │   └── tier_selector.py
│   │   ├── memory/
│   │   │   ├── checkpointer.py
│   │   │   └── chat_log.py            # + ingested_via, answered_by
│   │   └── core/
│   │       ├── concurrency.py
│   │       ├── cache.py
│   │       ├── rate_limiter.py
│   │       └── retry.py
│   ├── tests/
│   └── requirements.txt               # + docling, colpali-engine, torch==2.5.1
├── frontend/
│   ├── src/
│   │   ├── components/                # + file-attach control (not yet designed, §16)
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── index.html
│   └── package.json
├── docker-compose.yml
├── .env.example
├── DPR.md
└── README.md
```

## 16. Development Roadmap & Current Status

| Phase | Deliverable | Status |
|---|---|---|
| 1 — Foundations | Scaffold, config, Gemini + Tavily, LangSmith | ✅ Complete |
| 2 — Core pipeline | Search → rank → chunk/embed → retrieve → generate | ✅ Complete |
| 3 — Conversational memory | Checkpointer, contextualization, chat log | ✅ Complete |
| 4 — Concurrency & API hardening | Batch, semaphores, Redis, tests | ✅ Complete |
| 5 — UI design | 6-screen Stitch design | ✅ Complete |
| 6 — Frontend implementation | React app wired to backend | 🟡 Built, known issues open |
| 7 — Production hardening | Citation UI fixes, quality bar, sessions endpoint, streaming, orphaned-session fix, docker-compose | 🔵 In progress — **finish this before starting Phase 8/9** |
| 8 — Multi-provider LLM gateway | LiteLLM Router, tier routing, LangSmith multi-provider verification | ⚪ Scoped, not started |
| **9 — Multi-modal ingestion (this revision)** | `docling_extract`/`colpali_retrieve`/`vision_generate` nodes, attachment-upload endpoint, quality-check routing, `torch==2.5.1` pin, frontend file-attach UI (needs a Stitch design pass — not yet done) | ⚪ **Newly scoped, not started** |

**Explicitly not a phase:** a supervisor-agent layer or a guardrails framework — both evaluated and intentionally excluded from the roadmap (§21).

## 17. Evaluation / Success Criteria

Unchanged from v3, plus:

- **Multi-modal routing accuracy *(new)*:** the Docling quality-check correctly routes text-extractable documents to the fast/cheap path and visual/scanned documents to the ColPali fallback, measured against a labeled fixture set (§13).

## 18. Risks & Mitigations

Unchanged from v3's table, plus:

| Risk | Mitigation |
|---|---|
| **Retrieved web content could contain an embedded instruction attempting to hijack the model (indirect prompt injection)** *(new, unmitigated)* | **No mitigation implemented in this revision** — a deliberate product decision to keep guardrails work of any kind out of scope for now (§21.3), not an oversight. Flagged here so the exposure is visible and can be revisited explicitly if the project's scope changes, rather than silently assumed handled. |
| **ColPali/MPS path does not scale to concurrent multi-user visual-document traffic** *(new)* | Explicitly scoped for the project's actual "occasional attachment" usage pattern (§11); if traffic patterns change, this requires revisiting the always-on-GPU tradeoff in §21.2, not silently absorbing the load. |
| Fallback model answers lower quality than Gemini's under load | Per-provider answer-quality evaluation; `answered_by` logged |
| Embeddings remain single-provider (Gemini-only) | Explicitly scoped out, tracked as an open gap |
| Accidentally calling a paid OpenRouter model instead of `:free` | Router config hard-codes exact `:free` model IDs |

## 19. Future Enhancements

Unchanged from v3, plus:

- Revisit the always-on-GPU decision (§21.2) if usage moves from occasional to sustained multi-user visual-document traffic.
- Revisit the no-guardrails decision (§21.3) if the project scope expands to handle genuinely sensitive data, is exposed to untrusted/public users, or grading criteria specifically call for it — until then it remains explicitly out of scope.

## 20. Multi-Modal Input Handling — Finalized Architecture

This supersedes v3's placeholder §20 ("not scheduled unless prioritized"). It is now designed and scoped as Phase 9 (§16).

### 20.1 Design

```mermaid
flowchart TD
    IN["Incoming request"] --> TYPE{"Has a PDF/image attached?<br/>(conditional edge)"}

    TYPE -- "no — plain text query" --> P1["Existing pipeline:<br/>Tavily search → BM25 rank →<br/>chunk/embed → Chroma retrieve"]
    P1 --> GEN["Answer generation node<br/>LLM Gateway (§6): Gemini / Groq / OpenRouter / HF"]

    TYPE -- "yes" --> DOC["docling_extract node<br/>(CPU, local, free)"]
    DOC --> Q{"Extraction quality check<br/>(conditional edge)"}
    Q -- "good — normal text PDF/PPTX" --> CHUNK["Chunk + embed extracted text<br/>→ Chroma retrieve"]
    CHUNK --> GEN

    Q -- "poor — scanned / chart-heavy" --> P3["colpali_retrieve node<br/>(MPS, local) → relevant page images"]
    P3 --> VGEN["vision_generate node<br/>OpenRouter free vision model"]

    GEN --> OUT["Final answer + citations"]
    VGEN --> OUT

    OUT --> LS["LangSmith trace + per-node pass/fail<br/>logged to chat log (ingested_via, answered_by)"]
```

### 20.2 Routing logic

```python
def route_document(file_bytes: bytes) -> str:
    docling_result = run_docling(file_bytes)          # handles PDF, PPTX, and other doc types
    avg_chars_per_page = len(docling_result.text) / max(docling_result.num_pages, 1)
    if avg_chars_per_page > MIN_CHARS_PER_PAGE_THRESHOLD:
        return "path_text"     # trust Docling's extraction; joins the existing text pipeline at step 6
    return "path_visual"       # fall through to ColPali
```

Both branches are plain conditional edges added to the existing `pipeline.py` `StateGraph` — no new orchestration framework, per §21.1.

### 20.3 Why Docling first

Most uploaded PDFs (reports, articles, slide exports) are genuinely text-extractable; Docling handles these for free, on CPU, in a fraction of a second per page. Reserving the slower, heavier ColPali path only for documents that actually need visual understanding (scanned pages, chart-heavy slides, complex layouts) keeps the common case fast and the expensive case rare — matching the project's actual "PDF/image uploads happen only sometimes" usage pattern.

### 20.4 Why local MPS, not a cloud GPU

Evaluated in detail (§21.2): always-on cloud GPU hosting for ColPali runs roughly $100–250/month depending on GPU tier — incompatible with this project's all-free-tier budget. Because usage is occasional rather than sustained, running ColPali locally on the developer's Mac via Apple Silicon MPS (with `torch==2.5.1` pinned — `torch 2.6.0` has a documented MPS compatibility bug with ColQwen) is free and fits the actual traffic pattern. This does not scale to high-concurrency visual-document traffic (§11, §18) — a deliberate, documented tradeoff, not an oversight.

### 20.5 What generates the final answer

ColPali only retrieves the relevant page images — it does not generate an answer. The retrieved images are passed to a **vision-capable model via the existing OpenRouter free tier** (not Gemini, per the project's stated preference to avoid a Gemini-specific dependency for this path), which reads them and produces the cited answer. The exact free vision model ID is checked at build time since OpenRouter's free-model listings rotate.

## 21. Rejected / Deferred Approaches — Documented Decisions

This section exists so that alternatives seriously considered during design — and *not* built — are on record with their reasoning, not silently absent. This was reviewed explicitly during design and is treated as part of the DPR, not a gap.

### 21.1 A master/supervisor-agent orchestration layer — rejected

Considered: wrapping the pipeline's three ingestion paths (text / Docling / ColPali) in a formal multi-agent Supervisor architecture (e.g. `langgraph-supervisor`), with a "master agent" dispatching to "worker agents" and a separate monitoring agent.

Rejected because: the existing `StateGraph` already performs this exact function. A conditional edge *is* a dispatch decision; each node already is a specialized, single-purpose unit; LangSmith already traces every node automatically. Adding a Supervisor-agent abstraction on top of a graph that already routes conditionally would add a second orchestration layer describing what the first one already does, a new library dependency, and non-deterministic LLM-based routing in place of decisions that are already plain boolean checks (has attachment? did Docling extraction meet the quality threshold?) — strictly worse for cost, latency, determinism, and testability than the conditional edges already in use. See §3 and §20.1 for the resulting design, and the reasoning captured in-conversation on 2026-09-19.

### 21.2 Always-on cloud GPU hosting for ColPali — rejected

Considered: renting a persistent GPU instance (RunPod/Vast.ai) to run ColPali/ColQwen as a continuously available service.

Rejected on cost grounds: ~$0.34/hr for an RTX 4090-class GPU (~$250/month always-on), or roughly $100–180/month even for a smaller/older card — a real recurring cost incompatible with this project's all-free-tier budget, and not justified by the project's actual "occasional attachment" traffic pattern. Local MPS inference (§20.4) was adopted instead. A serverless, pay-per-second GPU option was identified as a viable *future* middle ground if usage ever becomes sustained rather than occasional (§19), but was not pursued for this revision since it still requires ongoing spend the project doesn't currently need.

### 21.3 LLM guardrails — no guardrails work in scope, of any size

Considered: (a) a full guardrails framework (e.g. NeMo Guardrails, Guardrails AI) for content moderation, topic restriction, and PII scrubbing, and (b) a narrower, targeted mitigation for one specific attack surface (indirect prompt injection via retrieved web content — untrusted text delimiting in the generation prompt).

**Decision: neither is in scope for this revision.** This was an explicit product call, not a technical judgment that (b) was unnecessary — it was evaluated as cheap and relevant, but the decision was made to keep guardrails work of any scope out of the project for now. The identified exposure (an embedded instruction in a fetched webpage could attempt to steer the model) is left unmitigated and recorded as an open, known risk (§18) rather than silently handled. If this decision changes later, §19 is where to pick it back up.
