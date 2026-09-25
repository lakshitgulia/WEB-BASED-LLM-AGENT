# Conversational Web-Grounded RAG Assistant

*Detailed Project Report (DPR) · GenAI Internship Project · Originally authored September 2026 · Updated September 2026 (v13 — Phase 9 completed and this document brought back into accuracy with the real, built, committed system: every workstream A–H, both gap closures (document-citation snippets, `web_search_status` persistence with a real in-place migration), the real `interrupt()`/`Command(resume=...)` pause/resume mechanism actually implemented for both the ambiguous-intent ask and the search-failure document offer, the adaptive answer-depth fix, and Ollama's status corrected from "planned" to "deliberately, permanently deferred — never wired in")*

> **Revision note (v14):** One new fix, closing a real gap this document itself had flagged as open (§18: "Embeddings remain single-provider (Gemini-only)").
>
> **Embeddings now have a fallback, not just generation.** If every Gemini key's embedding quota is exhausted or Gemini embedding otherwise fails mid-turn, the turn is re-embedded from scratch (chunks and query together, by the same model — never mixed) by a local `BAAI/bge-small-en-v1.5` model, run in-process via plain `transformers` (deliberately not `sentence-transformers`, which pulls in `torch` at every process's startup even when the fallback is never used — commit `a63101d`). The model is downloaded into the Docker image at build time (`backend/Dockerfile`), so the runtime load path (`local_files_only=True`) never attempts a network fetch mid-request. If the local model also fails, the user gets an honest, specific message — a still-spent Gemini quota keeps its own message (with the reset time); any other double failure gets "The search service is temporarily unavailable." Embeddings now have their own per-key daily quota tracking (`get_embedding_key_pool`, `92a62a2`), separate from generation. See §6, §7, §18.
>
> **Revision note (v13):** An accuracy pass, not a design change — corrects drift between this document and the real, committed system, plus one small new fix.
>
> **Phase 9 is complete.** Every workstream this document previously described as planned or in-progress is built, tested, and committed: the attachment/resume endpoints, Docling+ColPali extraction, sequential intent classification, the no-prompt flow, and — the two pieces v11/v12 left as real pauses rather than silent answers — the ambiguous-intent ask and the search-failure document-offer ask are both implemented as genuine LangGraph `interrupt()`/`Command(resume=...)` pauses (not the abstract `ask_user()` placeholder §20.2's pseudocode previously showed), proven live in-browser with real pause/resume HTTP round trips. Two gaps this document had explicitly flagged are also closed: a document-sourced citation now carries the real retrieved excerpt as `snippet` instead of a dead `attachment://` link (§20.6), and `web_search_status` is now persisted to the chat log via a real, working migration (§9) — a lightweight `inspect()`-then-`ALTER TABLE` check, not the Alembic this document previously said to adopt.
>
> **Corrected, not new:** the Phase 8 gateway (§6) was already built and verified as of the last revision, but this document's own roadmap table (§16) still listed it "not started," contradicting §6 outright. Fixed. Also corrected: the Gemini-first dispatch path's "one clean live success not yet captured" open item (§6) — it has been, trace `01a0cd36-d52e-7cd0-ad97-5ddd572779cb`, full `generate`→`persist_turn` success with zero fallback triggered. And: `answered_by`/`answer_source` (§9) were designed in earlier revisions but never implemented — nobody asked for them and no code exists for them; marked as such rather than left implied-built. Ollama (§6, §7, §20) is corrected from "planned last-resort tier" to a deliberate, standing deferral — scoped, never wired into any code path, because the 4-provider cloud chain (Gemini → Groq → OpenRouter → Hugging Face) has proven sufficient in every live test so far.
>
> **One real new fix, not a Phase 9 workstream:** answers were coming back too short — the generation prompt's depth guidance was vague enough that the model defaulted minimal. Rewritten with concrete, adaptive guidance (roughly two paragraphs for a substantive web-grounded question, roughly half-to-one paragraph for a document-only answer, thin content or an explicit brevity request always overriding upward or downward) — commit `35ce63b`. Live-verified against 4 real scenarios (broad topic, narrow factual question, explicit "keep it short" request, document-only answer); the quantitative 14-prompt keyword-coverage regression check is a **tracked, deferred open item** (see the project memory `project-depth-fix-keyword-coverage-recheck`) — blocked on a live Gemini "high demand" period at verification time, not skipped or assumed fine. A same-prompt diagnostic run through Groq instead (unscored, not a substitute) showed no sign of collapse.
>
> See §6, §9, §10, §15, §16, §20 for the corrected detail. All v12 content otherwise carries forward unchanged.

> **Revision note (v12):** Resolves DPR §15's long-standing open architecture question, confirmed live rather than assumed.
>
> **The torch/Python-3.13 half of the problem is a stale pin, not a real blocker.** Live-verified: `torch==2.5.1` genuinely has no Python 3.13 wheel, but `torch==2.13.0` installs cleanly, has working MPS support (`torch.backends.mps.is_built()`/`is_available()` both `True`, confirmed with a real tensor op on the `mps` device), and satisfies `colpali-engine==0.3.18`'s own `torch>=2.2.0,<2.14.0` constraint. Simply unpinning the version resolves this part.
>
> **The MPS/Docker half is real and permanent — no version bump fixes it.** MPS is Apple's Metal API; it does not exist on Linux, at any torch version, on any hardware. The backend's Docker image is Linux-based, so ColPali's MPS acceleration can never run inside the container `docker-compose` builds, full stop.
>
> **Decision: Option A — ColPali runs as a standalone host-side process**, native on the Mac (its own venv, unpinned torch + colpali-engine), called by the Dockerized backend over HTTP. This is documented as **developer-machine-only**, the same framing already used for the Ollama fallback (§6) — `docker-compose up` alone does not include it, and it never runs this way in any deployed/hosted environment.
>
> **New: explicit non-Mac degradation behavior**, closing a real gap the original decision didn't cover. A machine that is not a Mac cannot run ColPali under any circumstance — not "needs setup," a structural hardware limitation. The system does not refuse scanned/image-heavy documents on such a machine: it runs Docling's normal text extraction anyway (the same extraction that always runs first) and, if the extraction-quality check comes back poor (the same threshold that would normally trigger the ColPali fallback), tells the user plainly that full support for scanned/image-based documents requires a Mac-only feature unavailable in this environment, extraction was attempted but may be incomplete. Plain text-based PDFs are entirely unaffected on any machine, Mac or not — this only concerns the visual-retrieval fallback path. Also distinguished from a *Mac* where the host-side ColPali process simply isn't running (a fixable "please start the ColPali service" message) versus a non-Mac machine (a structural, non-fixable limitation) — the system must tell these two cases apart and message accordingly, never a generic or misleading error in either case.
>
> See §20.4 and §21.2 for full detail. All v11 content otherwise carries forward unchanged.

> **Revision note (v11):** One behavioral reversal on top of v10, confirmed in conversation, not an audit finding.
>
> **Ambiguous intent now asks the user, instead of silently answering from the document.** v9 introduced a split: ambiguous intent got a silent document answer plus a disclosure note, while a failed web search got an explicit notice to the user. That split is now removed. As of v11, **both cases behave the same way — the system never silently guesses or substitutes, it always surfaces the situation to the user.** Specifically, on ambiguous intent the system asks a direct, binary question: *"web search, or answer only from your document?"* — exactly two options, no "both" offered at this point (even though "both" is a valid `intent_classify` outcome when the classifier IS confident), and no third free-text option. Whichever the user picks becomes that turn's routing decision, equivalent to what a confident `doc_only`/`web_only` classification would have produced. The disclosure-note mechanism from v9/v10 ("web search wasn't available right now, so I answered from your document") is removed entirely — it no longer applies to anything, since ambiguous intent no longer produces a silent answer.
>
> This does **not** change the no-prompt attachment flow (v10) or the failed-web-search rule (also unchanged) — those were never part of this split and stay exactly as they were. It also does not change `intent_classify`'s confident outcomes (`doc_only` / `web_only` / `both`) — only what happens when it genuinely cannot decide.
>
> See §20.6 for full logic. All v10 content otherwise carries forward unchanged.

> **Revision note (v10):** One structural change on top of v9, confirmed in conversation, not an audit finding.
>
> **The no-prompt attachment case is now fully specified**, closing the gap v9 left open ("what happens if there's an attachment but no typed question" was undefined territory in v9). It branches into two distinct flows depending on whether the user typed anything alongside the file:
>
> - **Prompt present** (unchanged from v9): extract → `intent_classify` reasons over extracted content + query → doc-only / web-only / both / ambiguous, per §20.2/§20.6.
> - **Prompt absent** (new in v10): extract → `intent_classify` is **bypassed entirely** (there's no ambiguity for it to resolve — the outcome is fixed by the rule itself) → keywords are pulled from the extracted document content only (no query exists to contribute keywords) → web search runs on those keywords → **the final answer is built from web results only — the extracted document content is never passed to generation and never cited**, even though it was fully analyzed to produce the search keywords.
>
> **Web-search-failure handling is now unified across both flows.** Previously (v9) this only had a defined behavior in the prompt-present flow. As of v10, if Tavily fails or returns nothing usable in *either* flow, the system tells the user plainly that web search isn't working, and offers to answer from the document **only if the user explicitly asks** — never automatically, and never silently. In the no-prompt flow, this is the one case where the "document never enters the answer" rule relaxes: since there's otherwise nothing to answer from, an explicit user request is treated as sufficient reason to use the already-extracted document content.
>
> See §20.2 and §20.6 for full logic. All v9 content otherwise carries forward unchanged, including the sequential extract-then-classify design for the prompt-present case, and all v5-and-earlier scope decisions (multi-modal input in-scope; supervisor-agent layer and all guardrails work out-of-scope).

> **Revision note (v9):** *(carried forward for history)* Attachment handling became a sequential extract-then-classify flow instead of parallel. The "ask, don't guess" rule split into two behaviors: ambiguous intent → silently answer from the document with a disclosure note; failed web search → tell the user plainly, only fall back to the document if asked. A local Ollama 3B model was confirmed as the absolute last-resort fallback for both the intent classifier and final generation.

> **Revision note (v8):** *(carried forward for history)* Attachments no longer bypass web search by default. An LLM intent classifier decided, per query, whether an attachment-bearing prompt should be answered from the document alone, from live web search alone, or from both — originally running in parallel with extraction (superseded by v9's sequential design). A local Ollama tier was proposed as the absolute last resort.

> **Revision note (v7):** GitHub Models — the optional fifth gateway provider since v3 — was retired by GitHub on 2026-07-30 and removed from the design. The gateway remains a genuine four-provider pool (two pooled Gemini keys, Groq, OpenRouter, Hugging Face).

> **Revision note (v6):** Incorporated a full Phase 7 reconciliation report (2026-09-19): fixed documentation drift (missing endpoints/files in §10/§15), recorded the async/sqlite checkpointer defect (§15), the real Gemini quota shape (§6), and a Python-version conflict in the Phase 9 `torch==2.5.1` pin (§15).

## Executive Summary

This project builds a **conversational, web-grounded question-answering system** — a Gemini-style assistant that, for any user prompt, extracts keywords, performs live web search, retrieves and ranks the most relevant results, chunks and embeds their content, retrieves the most relevant passages, and generates a grounded answer with explicit source citations. Unlike a static RAG system over a fixed document set, retrieval here happens **live against the open web on every query**, which is the core technical challenge and the main evaluation focus of this project.

Two capabilities are treated as first-class requirements rather than add-ons: **multi-request concurrency** and **conversational memory**. The system is built on **LangChain + LangGraph** for orchestration, **LangSmith** for observability, **Google Gemini (pooled, 5 keys) → Groq → OpenRouter → Hugging Face** *(corrected v13: a local Ollama 3B last-resort tier was scoped in earlier revisions but deliberately never wired in — §6 — the 4-provider cloud chain proved sufficient)*, behind a **LiteLLM Router** for the 3 non-Gemini providers, **Tavily** for web search, and **Chroma** as the vector store. The frontend is a **custom React application** built from a Google Stitch design.

**Multi-modal input (v4/v5):** uploaded PDFs/images are handled by a **Docling-first, ColPali-fallback** hybrid — both implemented as ordinary conditional nodes inside the *same* `StateGraph` already powering the text pipeline, not a separate agent framework.

**v9:** attachment extraction runs *before* the doc-vs-web decision, not alongside it; the intent classifier reasons over the extracted content, not just the query; ask-don't-guess split into ambiguous-intent vs. failed-search behaviors; Ollama 3B was scoped as a last-resort fallback for classifier and generation at this point — *(corrected v13: it was never actually wired in — §6)*.

**v10:** the no-prompt attachment case is now fully specified. An attachment with **no typed question** always fully extracts, searches the web using document-derived keywords only, and answers **strictly from web results** — the document itself is never used as answer source material in this flow. `intent_classify` is skipped entirely for this case, since the outcome is deterministic. Web-search failure handling is now the same rule in both the prompt-present and prompt-absent flows: tell the user plainly, fall back to the document only on explicit request.

**New in v11:** ambiguous intent no longer produces a silent document answer. It now stops and asks the user a direct binary question — web search, or document only — with no "both" option offered and no disclosure-note mechanism. Ambiguous intent and failed web search now behave the same way in spirit: the system never guesses or silently substitutes, it always surfaces the situation and lets the user (or an explicit follow-up request) decide.

## 1. Objective & Scope

**Primary objective:** Deliver a production-ready backend service and matching frontend that takes a natural-language prompt (optionally with an attached PDF or image), searches the live web and/or the attached document, grounds its answer in the top matching results, and returns a detailed, cited answer — supporting multi-turn conversations, concurrent traffic, and resilience against any single LLM provider's rate limits or downtime.

**In scope**

- Single-turn and multi-turn (chat history aware) question answering.
- Live web search grounding.
- Keyword extraction and keyword-driven relevance scoring of search results.
- Chunking, embedding, and vector retrieval over content fetched at query time.
- Citation of every claim back to a source URL.
- Detailed, keyword-comprehensive answers with a measurable quality bar (§17).
- Display of the top search results actually consulted (up to 10).
- Concurrent handling of multiple prompts/sessions.
- Tracing/observability via LangSmith.
- A production-style, one-command Docker Compose deployment.
- Multi-provider LLM resilience: generation/contextualization survives any single provider being rate-limited or down (§6).
- **Multi-modal input:** a user-attached PDF or image is parsed using Docling for text-extractable documents and a local ColPali/ColQwen visual-retrieval fallback (paired with a vision-capable LLM) for scanned/chart-heavy documents. Full detail in §20.
- **Sequential extraction-then-classify (v9):** when a query accompanies the attachment, an LLM intent classifier reasons over the extracted content plus the query to decide doc-only / web-search / both / ambiguous. *(Corrected v13: an Ollama 3B last-resort tier was scoped for both the classifier and the generator in earlier revisions but was never wired in — the real chain stops at Gemini/Groq/OpenRouter/HF, §6.)* Full detail in §20.2, §20.6, §6.
- **The no-prompt attachment flow (v10):** an attachment with no accompanying query is always fully extracted, searched on document-derived keywords, and answered strictly from web results, bypassing the intent classifier entirely. Full detail in §20.2, §20.6.
- **New in v11 — ask, don't guess, unified:** on ambiguous intent, the system asks the user a direct binary question (web search or document-only) instead of silently answering from the document; this now behaves the same way as the failed-web-search rule — never guess or substitute silently, always surface the situation and let the user decide. Full detail in §20.6.
- **New in v12 — ColPali architecture resolved, non-Mac degradation defined:** ColPali runs as a standalone host-side process on Apple Silicon only, outside Docker, called over HTTP — developer-machine-only, never a deployment dependency. On any non-Mac machine, scanned/image-heavy attachments are not refused; Docling extraction is attempted anyway and the user is told plainly that full scanned-document support isn't available there, distinct from a Mac where the ColPali service simply isn't running. Full detail in §20.4, §21.2.
- **New in v13 — Phase 9 complete, real pause/resume, adaptive depth:** every Phase 9 workstream is built and committed; both binary asks (ambiguous intent, search-failure document offer) are real LangGraph `interrupt()`/`Command(resume=...)` pauses, not a conceptual placeholder; a document-sourced citation carries a real excerpt instead of a dead link; `web_search_status` is genuinely persisted with a real in-place migration; and the answer-generation prompt now gives the model concrete, adaptive depth guidance instead of vague length rules. Full detail in §6, §9, §20.6.

**Out of scope (deliberate, with reasoning — see §21 for full detail on the largest rejected additions)**

- **A master/supervisor-agent orchestration layer** (e.g. `langgraph-supervisor`) wrapping the existing pipeline. Rejected: the `StateGraph` already dispatches to specialized nodes via conditional edges — functionally identical to a supervisor agent, without a second orchestration layer, a new dependency, or non-deterministic LLM-based routing where a plain boolean/query-presence check suffices. See §21.1.
- **LLM guardrails of any kind** — a full framework (e.g. NeMo Guardrails, Guardrails AI) with content moderation/topic restriction/PII scrubbing, **and** any narrower/targeted guardrail such as prompt-injection delimiting. Explicit product decision: no guardrails work in this revision. See §21.3. The ask-don't-guess and no-prompt-flow behaviors (§20.6) are reliability/accuracy logic, not guardrails, and do not reopen this decision.
- **Always-on cloud GPU hosting** for ColPali/ColQwen. Rejected on cost grounds (~$100–250/month), incompatible with the project's all-free-tier budget; local on-demand inference via Apple Silicon MPS is used instead. See §20.4 and §21.2.
- Fine-tuning any model.
- Enterprise SSO/auth.

## 2. Problem Statement

General-purpose LLMs cannot reliably discuss recent or post-cutoff information, and raw search results are too noisy and voluminous to hand an LLM directly — hence the retrieval layer at the core of this project. Further problems motivating the design:

- Depending on a single Gemini key is a single point of failure under concurrent traffic (addressed by §6).
- Restricting the assistant to plain-text web content leaves "read this PDF/image and answer from it" unaddressed (addressed by §20).
- Treating "attachment present" and "needs web search" as mutually exclusive misses cases where a question needs both the document and a live web check (addressed by §20.2, §20.6).
- **New (v10):** an attachment with no typed question is a distinct case from an attachment with a question — the correct behavior (full extraction for keyword purposes, but web-only answers) is different enough from the prompt-present case that treating them identically would either under-use the document (no keywords for search) or over-use it (citing document content the user never actually asked about).

## 3. High-Level Architecture

| # | Stage | What happens | Key technology |
|---|---|---|---|
| 1 | **Session intake** | Prompt attached to a `session_id`; prior turns loaded from persisted chat history. Also checks for an attached file. | FastAPI, LangGraph checkpointer |
| 1a | **Attachment extraction & routing** *(updated v10)* | No attachment → continue to step 2 only. Attachment present → `docling_extract` (with ColPali fallback, §20) runs **first**, always. Then a query-presence check branches: **query present** → `intent_classify` reasons over extracted content + query (§20.2, §20.6). **query absent** → `intent_classify` is **bypassed**; keywords are extracted from the document content alone and fed straight into web search; the extracted content itself is excluded from generation. | LangGraph conditional edge + LLM intent classifier (prompt-present case only) |
| 2 | **Query contextualization** | Rewrites follow-up prompts into standalone queries using recent history. | LLM Gateway → Gemini (tier `smart`) |
| 3 | **Keyword extraction** | Query reduced to key terms/phrases; for attachment turns, also runs on extracted document content per §20.2/1a above. | YAKE |
| 4 | **Web search** | Top 10 results (title, URL, snippet, full content) fetched. | Tavily Search API |
| 5 | **Keyword-based ranking/filtering** | Results scored against extracted keywords; full ranked top-10 retained and returned to the client. | BM25 (`rank-bm25`) |
| 6 | **Chunk + embed** | Truncated, capped, batch-embedded. Reconvergence point for Docling-extracted text **only when the document is a valid answer source for this turn** (prompt-present doc/both routes, or an explicit user-requested fallback after a failed search — §20.6). Never runs on document content in the no-prompt success path. | LangChain text splitters, Gemini Embeddings |
| 7 | **Vector store + retrieve** | Per-turn Chroma collection, similarity search. | Chroma |
| 8 | **Answer generation** | LLM gateway (§6) synthesizes a detailed, cited answer, scoped to whichever source(s) this turn's routing decided are valid (§20.2, §20.6). | LLM Gateway |
| 9 | **Citation assembly** | Chunk-level source metadata mapped to citation markers; returned alongside the top-10 list. | Custom post-processing |
| 10 | **Persist turn** | User message, answer, references, ingestion path, answer source, and which provider/model answered appended to chat history. | SQLite + LangGraph checkpointer |

All of the above — including the v10 query-presence branch — are nodes and conditional edges inside **one `StateGraph`**, per §21.1.

## 4. Conversational Memory & Chat History Design

Unchanged from v2/v3.

## 5. Component-by-Component Design Notes

Unchanged from v3. No prompt-injection delimiting or other guardrail logic is added in this revision — see §21.3.

## 6. Multi-Provider LLM Gateway & Resilience Layer

**Built, wired into the live pipeline, and verified (Phase 8, §16)** — `app/llm_gateway/router_config.py`, `tier_selector.py`, and `dispatch.py`. `generate_node` and query contextualization (`app/graph/nodes.py`) now call `dispatch.generate_structured()` by default; the pre-gateway direct-Gemini code path (`app/services/llm_client.py`) is kept and used only when a turn is explicitly marked `gemini_only` — the eval harness only (`backend/eval/run_eval.py`), so a scored run can never silently mix in a non-Gemini answer.

**Live verification (2026-09-22):** the forced-failure path was proven with a REAL failure, not a mock — the app's own daily-quota mechanism (`GENERATION_QUOTA_PER_DAY=0`) genuinely refused every Gemini key, and the turn fell through to a real Groq call and returned a complete, correctly-cited answer, confirmed end-to-end via the live `/chat` endpoint and a real LangSmith trace showing the nested fallthrough (`generate` → `gateway_generate_structured` → `router_fallback_structured`, all successful) — resolving this section's own long-open "confirm LangSmith traces calls made through non-Gemini providers" item. The Gemini-succeeds path is the exact, unmodified code Phase 7 already proved live and repeatedly (`build_structured_llm`/`invoke_structured`, called first, unchanged) and is covered by dedicated unit tests asserting the wiring calls it before ever considering the gateway; one live turn this round did reach a real Gemini API call through the new wiring (a genuine `GoogleRateLimitError` came back, proving the call reached Google), but a clean zero-fallback live success was not captured in this specific round — the shared daily quota ran out (consumed partly by the concurrent Phase 7 background task) before a completely clean confirmation could be captured. Not treated as unverified — see the reasoning above — but recorded honestly rather than claimed as directly observed.

**RESOLVED (v13, 2026-09-23):** captured incidentally as a side effect of live Phase 9 verification, not a dedicated probe — LangSmith trace `01a0cd36-d52e-7cd0-ad97-5ddd572779cb`. First `ChatGoogleGenerativeAI` attempt returned a real `503 UNAVAILABLE — high demand` error; the SAME provider's retry (not a fallback to Groq/OpenRouter/HF) succeeded; `generate` → `citation_assembly` → `persist_turn` all completed successfully, with `persist_turn`'s own persisted output matching character-for-character what was independently observed live in the browser. Zero fallback to a non-Gemini provider was ever triggered. This closes the open item below.

Two real defects were found and fixed while verifying live (not present in the design, only in the first implementation): the fallback JSON-mode prompt needed a much larger token budget (800 → 4096) than a toy test suggested, since a real, comprehensive, multi-citation answer plus a reasoning-model's hidden reasoning tokens needs real headroom; and the schema-in-prompt instructions needed an explicit warning against returning bare values (e.g. `"citations": [1, 2, 3]`) where nested objects were required, which a fallback model did on the first real attempt.

**Architectural decision — Gemini-first dispatch, not a Router entry (2026-09-22, "option (c)"; deviates from the single-Router sketch this section originally showed):** Gemini is tried FIRST, directly, through the existing, **completely unmodified** `gemini_key_pool.GeminiKeyPool` — its own retry policy (`core/retry.py`) and per-key daily quota accounting (`core/rate_limiter.py`, Redis-backed) apply exactly as before, for however many Gemini keys are configured (currently 5, never hardcoded to a fixed count). Gemini is **never** a Router `model_list` entry and never goes through LiteLLM's own retry/cooldown/rpm-tpm bookkeeping. Only when every Gemini key is exhausted for the day, or Gemini fails some other way that survives its own retries, does `dispatch.py` fall through to the Router for Groq/OpenRouter/Hugging Face. Why: LiteLLM's cooldown/rpm-tpm tracking has no concept of a per-day quota and isn't Redis-backed by default — routing Gemini through it would silently desync it from the Redis counters `GeminiKeyPool` already keeps correctly (the exact failure mode this project already hit once, when the Gemini SDK's own hidden retry drained a key's budget uncounted). Two alternatives were considered and rejected: replacing the existing tracker with LiteLLM's native tracking (no first-class daily-budget concept to map Google's real per-project-per-day cap onto), and routing Gemini through the Router with its retries disabled via a custom LiteLLM provider adapter (more uniform with the original sketch, but real added complexity and a new bug surface for no correctness benefit). This also **resolves** the "Retry/rate-limiter ownership" open item this section previously flagged — see its note below.

**Provider pool (the Router itself):** Groq, OpenRouter (`:free` models only), Hugging Face — pooled behind a LiteLLM `Router`. GitHub Models remains removed (retired 2026-07-30, §v7 note).

**Three routing layers:**
- **Layer 1 (automatic, Router-internal):** `usage-based-routing-v2` load-balances within the `fast` tier if it ever has multiple entries; `fallbacks` cascades `fast → fallback` when `fast` (Groq) is exhausted. There is no `smart` tier inside the Router — see the dispatch decision above.
- **Layer 2 (custom heuristic):** `score_complexity()` — prompt length, question count, connective words — prefers `smart` (which now means "try Gemini first", not a Router tier) for harder prompts.
- **Layer 3 (custom, project-specific):** `KEYWORD_TIER_MAP` — comparison/analysis/citation language → `smart` (Gemini-first); simple lookups → `fast` (skips Gemini, straight to the Router). Checked before the complexity score.

```python
# app/llm_gateway/router_config.py — the Router owns ONLY Groq/OpenRouter/HF:
model_list = [
    {"model_name": "fast", "litellm_params": {"model": "groq/openai/gpt-oss-20b", "api_key": os.getenv("GROQ_API_KEY"), "rpm": 30, "tpm": 10000}},
    {"model_name": "fallback", "litellm_params": {"model": "openrouter/nvidia/nemotron-3-super-120b-a12b:free", "api_key": os.getenv("OPENROUTER_API_KEY"), "rpm": 20}},
    {"model_name": "fallback", "litellm_params": {"model": "huggingface/Qwen/Qwen2.5-72B-Instruct", "api_key": os.getenv("HUGGINGFACE_API_KEY")}},
]
router = Router(model_list=model_list, routing_strategy="usage-based-routing-v2",
                 fallbacks=[{"fast": ["fallback"]}], num_retries=2, cooldown_time=30)

# app/llm_gateway/dispatch.py — Gemini is tried FIRST, entirely outside the Router:
def generate(prompt):
    if select_tier(prompt) == "smart":
        try:
            return call_gemini_via_existing_key_pool(prompt)  # gemini_key_pool.py, unmodified
        except Exception:
            pass  # every key exhausted for the day, or Gemini failed some other way
    return router.completion(model="fast", messages=[{"role": "user", "content": prompt}])
```

- Embeddings are a direct Gemini call first, not gateway-routed — but not single-provider any more (v14): a local `BAAI/bge-small-en-v1.5` model (`app/services/embedding_service.py`) serves the whole turn if Gemini embedding fails, so a Gemini outage or a spent embedding quota no longer fails every turn outright.

**Per-provider live verification, through the actual wired path (2026-09-22)** — each provider confirmed with a real call through `dispatch.generate_structured()` (not the standalone reachability check in `test_llm_gateway_live.py`, which only ever proved raw connectivity, not structured-output compliance through the real wiring):
- **Groq:** confirmed via a genuinely, not synthetically, exhausted Gemini quota falling through for real — real 200 from `groq/openai/gpt-oss-20b`, valid structured output.
- **OpenRouter:** confirmed via a real call isolated to the OpenRouter deployment — real 200 from `openrouter/nvidia/nemotron-3-super-120b-a12b:free`, valid structured output. This closes a real gap: it had previously only been checked in isolation, never through `dispatch.py`.
- **Hugging Face:** `meta-llama/Llama-3.1-8B-Instruct` was reachable but, checked the same way, consistently returned the JSON Schema itself instead of a filled-in instance — a real, reproducible structured-output failure, not fixed by a strengthened prompt. Replaced with `Qwen/Qwen2.5-72B-Instruct` (same providers, novita/featherless-ai/deepinfra, confirmed free — this HF account is not Pro), which passed the identical live check (both `StandaloneQuery` and the nested-object `AnswerWithCitations` schema) on the first attempt, no prompt tricks. **Known characteristic, not a problem to fix now:** at 72B parameters this is a substantially larger model than Groq's `openai/gpt-oss-20b` (20B) or the OpenRouter fallback — the last tier in the cascade is now the slowest one, so if this tier is ever actually invoked under real load, expect noticeably higher latency than the other two fallbacks.
- **Gemini:** the direct, unmodified success path — **RESOLVED (v13):** a clean, zero-fallback live success is now captured (trace `01a0cd36-d52e-7cd0-ad97-5ddd572779cb`, detail above). No longer an open item.

**Real quota math:** the actual Gemini free-tier limit is **20 `generateContent` calls per day per model, per Google Cloud project**, not per-minute. Keys pool into roughly (number configured) × 20/day since each comes from a separate Google Cloud project — currently 5 keys, ~100/day. `config.py`'s existing `GENERATION_QUOTA_PER_MINUTE` limiter needs a per-day limiter added — tracked as a Phase 7 item.

**Local Ollama 3B — DEFERRED (v13), never wired in.** Earlier revisions (v8/v9) scoped a locally-installed Ollama 3B model as an absolute last-resort tier behind the entire cloud chain, for two call sites: the intent classifier and the main answer-generation call. **Corrected here: no `ollama_fallback.py` or equivalent module exists anywhere in the codebase, and neither call site ever attempts an Ollama call.** This is a deliberate, standing deferral, not an oversight or something still pending — the real, built generation and classifier chains stop at the 4 real cloud providers:

- **Generation order (as actually built):** **Gemini → Groq → OpenRouter → Hugging Face.** If all four fail, the turn fails (a real, user-facing error), full stop — no fifth local tier.
- **Intent-classifier order (as actually built):** **Groq → OpenRouter → Hugging Face** (Gemini deliberately skipped to conserve daily quota, via `dispatch.generate_structured_router_only` — DPR §20.6). Same stopping point: no Ollama tier.
- **Why deferred rather than built:** the 4-provider cloud chain has proven sufficient in every live test across this project's whole history — no turn has ever failed all four providers in practice, so the fifth, local, deployment-inconsistent tier (present on a developer's machine, absent everywhere the system is actually hosted) was never worth the added complexity it would introduce. Revisit only if the 4-provider chain is ever observed failing outright in real use, not preemptively.

**Retry/rate-limiter ownership — RESOLVED (2026-09-22, "option (c)"):** `core/retry.py` and `core/rate_limiter.py` stay exactly as they were — Gemini-specific, untouched, unmodified — because Gemini traffic never reaches the LiteLLM `Router` at all (see the dispatch decision above). There is nothing to reconcile between the two systems: they never touch the same request. The Router's own retry/cooldown/rpm-tpm tracking applies only to Groq/OpenRouter/Hugging Face, where no pre-existing tracker or daily-project-cap concept exists for it to conflict with.

## 7. Technology Stack

| Layer | Library / Service | Role |
|---|---|---|
| Orchestration | `langchain`, `langgraph` | Pipeline definition, state management, conditional routing (text, multi-modal, and query-presence branches) |
| LLM Gateway | `litellm` (`Router`) | Multi-provider routing/failover — Gemini, Groq, OpenRouter, Hugging Face |
| LLM (text generation) | Gemini (`gemini-3.6-flash`) × 5 pooled keys, Groq, OpenRouter (`:free`), Hugging Face | Query contextualization, text answer synthesis |
| Embeddings | `langchain-google-genai` → `gemini-embedding-001`, falling back to a local `BAAI/bge-small-en-v1.5` (`transformers`/`torch`, CPU) | Vectorizing text chunks and queries. Gemini first, per-key daily quota tracked separately from generation; the local model serves the whole turn (chunks + query, one model, never mixed) if every Gemini key fails. Baked into the Docker image at build time — never downloaded mid-request (v14) |
| Web search | `langchain-tavily` (Tavily) | Live top-10 web results |
| Keyword extraction | `yake` | Extracting key terms from the query; from extracted document content when a query is present and web-routed (§20.2); from extracted document content **alone** when no query is present (§20.2, v10) |
| Result ranking | `rank-bm25` | Scoring results/chunks against keywords |
| Vector store | `chromadb` (`langchain-chroma`) | Per-turn ephemeral collections — **never populated with document content in the no-prompt success path (v10)** |
| Document parsing | `docling` | CPU-local structured text/table extraction — always runs on any attachment, regardless of query presence |
| Visual retrieval | `colpali-engine==0.3.18` (ColPali / ColQwen), `torch` unpinned (`>=2.2.0,<2.14.0` per colpali-engine; `2.13.0` confirmed working with real MPS ops), Apple Silicon MPS | Late-interaction visual page-image retrieval for scanned/chart-heavy documents. Runs as a **standalone host-side process** (§20.4, v12), never inside Docker — developer-machine-only, called over HTTP by the Dockerized backend. On non-Mac machines, this path is unavailable and Docling extraction is attempted instead (§20.4) |
| Vision generation | An OpenRouter free vision-capable model | Reads ColPali-retrieved page images, produces a text description feeding into keyword extraction / `intent_classify` as applicable |
| Intent classifier | LLM call via the gateway, router-only (Groq → OpenRouter → HF, §6) | **Prompt-present attachment turns only.** Reasons over extracted content + query. Decides document-only / web-search-only / both / ambiguous. Skipped entirely on prompt-absent turns. |
| Local LLM fallback | *(deferred, v13 — not built)* | An Ollama 3B tier was scoped in earlier revisions as an absolute last-resort fallback for the classifier and generation calls. No such module exists in the codebase and neither call site attempts it — the real chain stops at Gemini/Groq/OpenRouter/HF (§6). |
| Chat history persistence | `langgraph-checkpoint-sqlite` | Short-term/session memory |
| Application data | SQLite, `SQLAlchemy` | Sessions, messages (+ `web_search_status`, real, v13), citations (+ `snippet`, real, v13) — `ingested_via`/`answered_by`/`answer_source` are NOT persisted (§9) |
| Caching / rate limiting | `redis`, `redis-py` | Search-result cache; sliding-window rate limiter |
| Backend API | `FastAPI`, `uvicorn` | Async HTTP service, accepts file uploads |
| Config & secrets | `pydantic-settings`, `python-dotenv` | Environment-based configuration |
| Retries/backoff | `tenacity` | Resilient external API calls |
| Observability | `LangSmith` | Tracing — every node, including which of the two v10 attachment flows a turn took |
| Frontend | React 18, Vite, Tailwind CSS | Chat UI — needs a file-attach control (no-prompt-submit must be supported), not yet designed in Stitch (open item, §16) |
| Testing | `pytest`, `pytest-asyncio`, `pytest-mock` | Unit/integration/graph tests |
| Containerization | `Docker`, `docker-compose` | Reproducible environment |

**Explicitly not added** (§21): `langgraph-supervisor`, any guardrails framework, any cloud GPU hosting service.

## 8. External APIs & Credentials Required

Gemini ×5 (pooled), Groq, OpenRouter, Hugging Face, Tavily, LangSmith. GitHub Models removed (§v7 note). No new external credential is required for multi-modal support — Docling and ColPali run locally; vision-generation reuses the existing OpenRouter key with a free vision-capable model ID. No credential is required for the intent classifier — it reuses the existing Groq/OpenRouter/HF keys. *(Corrected v13: Ollama, a local daemon needing no API key, was scoped in earlier revisions but is not actually wired into any code path — §6.)*

## 9. Data Storage Architecture *(corrected v13 — matches the real schema, not earlier design intent)*

Unchanged from v3, plus, as actually implemented in `app/memory/chat_log.py`:

- **`messages.web_search_status`** *(real, v11-scoped/v13-persisted)*: `"ran"` / `"skipped_doc_only"` / `"failed"` / `None` (absent — every non-attachment turn, which never sets this key at all). There is no `"asked_ambiguous"` value; earlier revisions of this document described one, but no code path ever produces it — an ambiguous-intent turn resolves to `doc_only`/`web_only` before `web_search_status` is set, so it always ends up one of the three real values above (or `None`), never a fourth "was asked" marker.
- **`citations.snippet`** *(real, v13, Gap 1 closure)*: the real retrieved-chunk text for a document-sourced citation (`attachment://` scheme, not a real navigable link), `None` for a real web citation. Set once by `citation_assembly_node` and threaded straight through to persistence — not re-derived or truncated at the persistence layer.

**Designed in earlier revisions, never implemented — corrected, not an oversight:**
- `ingested_via` exists only as a live `ChatResponse` field (`app/schemas.py`) for the turn that just completed — it is **not** a column on `messages` and does not survive a session reload. A user who leaves and reopens a past attachment turn cannot see how that turn's document was ingested; only the live response carried it.
- `answered_by` and `answer_source` — no column, no field, no code reference anywhere in the codebase. Nobody requested them during Phase 8/9's actual build, so they were never added; DPR's earlier revisions described them as if implemented, which they never were.

**Migration — RESOLVED (v13).** The earlier "known gap" here said no migration tool existed and recommended adopting Alembic. That recommendation was reconsidered and rejected at implementation time in favor of something proportionate to the actual problem (one nullable column, one project, no migration history to manage): `get_engine()` (`chat_log.py`) calls `Base.metadata.create_all(engine)` as before — which only creates tables that don't yet exist, never altering an existing one — then, right after, `_ensure_web_search_status_column(engine)` checks via SQLAlchemy's `inspect()` whether `messages.web_search_status` already exists and, if not, issues one `ALTER TABLE messages ADD COLUMN web_search_status TEXT`. Runs on every startup; a fresh database gets the column directly from `create_all()` (the check is then a no-op), an existing database (this project's own local `app.db`, with real session history, was one) gets it added in place with zero data loss — verified directly against that real database, not just a synthetic test one. Alembic was deliberately not introduced: its value is managing many migrations over time with rollback/branching, which a single one-off column addition doesn't need.

## 10. API Design *(corrected v13 — three real endpoints were missing)*

Current endpoint list, matching `app/main.py` exactly:

| Endpoint | Method | Purpose |
|---|---|---|
| `/chat` | `POST` | Single prompt → `{answer, citations, sources_consulted, session_id}` |
| `/chat/batch` | `POST` | Multiple prompts, concurrent |
| `/chat/stream` | `POST` (SSE) | Streams pipeline status events (Extracting attachment → [Classifying intent, if a query was given] → Searching → Reading top results → Generating) then a final `done` event. Frontend's actual send path for text-only turns. |
| `/chat/attachment` | `POST` *(real, v13 — was "not yet decided")* | Multipart file upload (`file`, optional `message`, optional `session_id`). This is the route the "which route accepts a file" open item resolved to; an empty/absent `message` is a valid, first-class no-prompt turn (§20.2), not an error. Response adds `ingested_via` on this route only (live-response-only, not persisted — §9). May return `awaiting_choice` instead of a normal answer if the turn pauses on the ambiguous-intent ask or the search-failure document offer (§20.6). |
| `/chat/resume` | `POST` *(real, v13)* | Resumes a turn paused by `/chat/attachment` on either binary ask — body `{session_id, choice}`, `choice` one of the four literal values across both asks. 404 if that session isn't actually paused. |
| `/sessions` | `GET` | Lists all sessions |
| `/sessions/{id}/history` | `GET` | Full chat history for a session |
| `/sessions/{id}` | `PATCH` *(real, v13)* | Renames a session — body `{"title": "..."}`; 404 if it doesn't exist |
| `/sessions/{id}` | `DELETE` | Clears a session |
| `/health` | `GET` | Liveness/readiness |

## 11. Concurrency, Traffic Handling & Scalability

Unchanged from v3. The ColPali/MPS path is not designed for concurrent multi-user throughput — appropriate for the "occasional attachment" pattern (§20.4), not high-volume simultaneous visual-document traffic.

## 12. Security & Configuration Management

Unchanged from v3. No guardrail or prompt-injection mitigation added — see §21.3.

## 13. Testing Strategy

Unchanged from v3, plus:

| Layer | Approach |
|---|---|
| **Docling extraction tests** | Fixture PDFs (clean text, scanned/image-only, mixed) asserting quality-check routing |
| **ColPali retrieval tests** | Mocked visual retrieval + vision-model response, asserting cited answer assembly from page images |
| **Intent classifier tests** | Fixture query + extracted content pairs, labeled doc-only / web-only / both / ambiguous, asserting correct routing and gateway-chain exercise on mocked failures |
| **Ambiguous-intent tests** *(updated v11)* | Deliberately ambiguous fixture queries (prompt-present only), asserting the graph stops and presents the binary web-vs-document question, with no silent doc-answer, no disclosure note, and no "both" option offered at this step |
| **Ambiguous-intent resume tests** *(new v11)* | Fixture responses to the binary question (user picks "web" / user picks "document"), asserting the turn resumes with routing equivalent to a confident `web_only`/`doc_only` classification |
| **No-prompt attachment tests** *(new v10)* | Fixture attachments with an empty/whitespace-only query, asserting: `intent_classify` is never called, keywords are derived from extracted content alone, and the generated answer contains no document-sourced citations — only web ones |
| **Unified web-search-failure tests** *(new v10)* | Mocked empty/erroring Tavily response run against **both** flows (prompt-present and prompt-absent), asserting identical behavior in both: a plain failure notice, and document fallback occurring only after an explicit follow-up request, never automatically |

## 14. Deployment Plan

Unchanged from v3.

## 15. Project Structure *(corrected v13 — reflects what's actually built, not planning intent)*

```
Web Based LLM/
├── backend/
│   ├── app/
│   │   ├── main.py                    # real: /chat, /chat/batch, /chat/stream, /chat/attachment, /chat/resume,
│   │   │                                 /sessions (GET/PATCH/DELETE), /sessions/{id}/history, /health — §10
│   │   ├── config.py
│   │   ├── schemas.py                 # real: Citation (+ snippet), ChatChoicePrompt, ChatResumeRequest, etc. — §9, §20.6
│   │   ├── graph/
│   │   │   ├── state.py               # real: attachment, extracted_content, extraction_method, ingested_via,
│   │   │   │                            intent, web_search_status fields
│   │   │   ├── nodes.py               # real: docling_extract_node, intent_classify_node, ask_web_or_doc_node
│   │   │   │                            (real interrupt()/Command(resume=...) pause), no_prompt_attachment_node,
│   │   │   │                            attachment_keyword_extraction_node, attachment_chunk_embed_retrieve_node,
│   │   │   │                            report_search_failure_node (real interrupt()/Command(resume=...) pause,
│   │   │   │                            its own binary ask), citation_assembly_node (document-snippet resolution)
│   │   │   └── pipeline.py            # real: query-presence + intent + search-failure conditional routing, §20.1
│   │   ├── services/
│   │   │   ├── keyword_extraction.py
│   │   │   ├── search_service.py
│   │   │   ├── ranking_service.py
│   │   │   ├── embedding_service.py
│   │   │   ├── contextualization_service.py
│   │   │   ├── llm_service.py         # real: shared prompt template + adaptive depth-target logic (v13)
│   │   │   ├── llm_client.py
│   │   │   ├── docling_service.py     # real
│   │   │   ├── colpali_service.py     # real — calls the standalone colpali_host/ process over HTTP, §20.4
│   │   │   ├── intent_classifier_service.py  # real — only invoked when a query accompanies the attachment
│   │   │   └── text_utils.py
│   │   ├── llm_gateway/               # real (Phase 8, complete)
│   │   │   ├── dispatch.py            # Gemini-first, falls through to the Router; no Ollama leg (§6)
│   │   │   ├── router_config.py       # Groq/OpenRouter/Hugging Face model_list
│   │   │   └── tier_selector.py
│   │   ├── memory/
│   │   │   ├── checkpointer.py        # RESOLVED: AsyncSqliteSaver in place (the old sync-saver defect is fixed
│   │   │   │                            and documented in this file's own comments) — proven working under
│   │   │   │                            CHECKPOINTER_BACKEND=sqlite across this project's live verification
│   │   │   └── chat_log.py            # real: web_search_status + citation snippet persisted; get_engine() runs
│   │   │                                an idempotent inspect()-then-ALTER-TABLE migration on every startup, §9
│   │   └── core/
│   │       ├── concurrency.py
│   │       ├── cache.py
│   │       ├── rate_limiter.py        # Gemini-specific, unchanged — never reconciled with the Router because
│   │       │                            Gemini traffic never reaches it (§6's dispatch decision)
│   │       ├── retry.py               # same as above
│   │       └── streaming.py
│   ├── eval/
│   │   └── run_eval.py                # 14-prompt keyword-coverage + LLM-judge harness
│   ├── tests/                          # 284 passing (§13)
│   ├── Dockerfile
│   └── requirements.txt               # real: litellm, docling — deliberately NOT colpali-engine/torch, which
│                                         live in colpali_host/'s own separate venv instead (§20.4)
├── colpali_host/                       # real, v12/v13 — standalone host-side ColPali process, its own venv,
│   │                                     Apple Silicon only, never part of docker-compose. See its own README.md
│   │                                     for full setup — not duplicated here.
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── frontend/
│   ├── src/
│   │   ├── components/                # real: InputBar.jsx (file-attach + no-query submission), ChoicePrompt.jsx
│   │   │                                (shared UI for both binary asks — ambiguous intent, search-failure offer),
│   │   │                                Sources.jsx (document-citation snippet card, not a dead link), Message.jsx,
│   │   │                                ChatThread.jsx, Sidebar.jsx, TopBar.jsx, and others
│   │   ├── hooks/useChat.js           # real: resolveChoice, resumeChat wiring for the pause/resume flow
│   │   ├── api.js
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── index.html
│   └── package.json
├── docker-compose.yml                  # sets CHECKPOINTER_BACKEND=sqlite; the async-checkpointer fix above
│                                         makes this genuinely work now, not just configured
├── .env.example
├── DPR.md
└── README.md
```

**RESOLVED in v12 — was an open note on Phase 9's `torch==2.5.1` pin:** two separate facts, live-verified, not assumed. (1) `torch==2.5.1` genuinely has no Python 3.13 wheel — but this is only a stale pin; `torch==2.13.0` installs cleanly, has confirmed working MPS support, and satisfies `colpali-engine`'s own version constraint, so unpinning resolves it. (2) MPS is Apple's Metal API and cannot exist on Linux at any torch version — this is structural and permanent, not a version problem, so the multi-modal ColPali path can never run inside the Linux Docker container `docker-compose` builds, no matter which torch version is used. **Decision: ColPali runs as a standalone host-side process** (its own venv, unpinned torch + colpali-engine) on Apple Silicon only, called by the Dockerized backend over HTTP — developer-machine-only, documented the same way as the Ollama fallback (§6), never a deployment dependency. See §20.4 for the non-Mac degradation behavior.

## 16. Development Roadmap & Current Status *(corrected v13 — Phase 8/9 statuses were self-contradictory against §6)*

| Phase | Deliverable | Status |
|---|---|---|
| 1 — Foundations | Scaffold, config, Gemini + Tavily, LangSmith | ✅ Complete |
| 2 — Core pipeline | Search → rank → chunk/embed → retrieve → generate | ✅ Complete |
| 3 — Conversational memory | Checkpointer, contextualization, chat log | ✅ Complete |
| 4 — Concurrency & API hardening | Batch, semaphores, Redis, tests | ✅ Complete |
| 5 — UI design | 6-screen Stitch design | ✅ Complete |
| 6 — Frontend implementation | React app wired to backend | 🟡 Built, known issues open |
| 7 — Production hardening | Citation UI fixes, sessions endpoint, streaming, orphaned-session fix, docker-compose | 🟡 Mostly complete — the quality bar itself is not fully met: keyword-topic coverage is 80.5% against an 85% target (a baseline measured on the pre-`35ce63b`/`bc96bf5` answer prompt — not comparable with later runs until re-baselined, §17), and the citation-validity judged sample is partial (10/14 prompts, 123/124 sentences supported where judged). Both accepted as sufficient rather than pursued further this revision, not silently dropped (§17) |
| 8 — Multi-provider LLM gateway | LiteLLM Router (Groq/OpenRouter/Hugging Face), Gemini-first dispatch, tier routing, LangSmith multi-provider verification | ✅ **Complete** — *(corrected v13: this row previously read "Scoped, not started," directly contradicting §6's own "Built, wired into the live pipeline, and verified" — §6 was correct, this row was stale)*. Ollama 3B was scoped in earlier revisions but deliberately never wired in — see §6. |
| **9 — Multi-modal ingestion** | `docling_extract`/`colpali_retrieve`/`vision_generate` nodes, `/chat/attachment` + `/chat/resume` endpoints, quality-check routing, frontend file-attach + binary-ask UI, sequential `intent_classify`, the no-prompt flow, the ambiguous-intent ask and the search-failure document-offer ask (both real `interrupt()`/`Command(resume=...)` pauses — §20.6), document-citation snippet treatment (§20.6), `web_search_status` persistence with a real in-place migration (§9), ColPali as a resolved host-side process with explicit non-Mac degradation (§20.4) | ✅ **Complete (v13)** — *(corrected v13: this row previously read "🟡 In progress" with most of its own contents marked "PLANNED" elsewhere in this document; all of it is built, tested, and committed)* |

**Explicitly not a phase:** a supervisor-agent layer or a guardrails framework (§21).

## 17. Evaluation / Success Criteria

Unchanged from v3, plus:

- **Multi-modal routing accuracy:** Docling quality-check correctly routes text-extractable vs. visual/scanned documents (§13).
- **Intent-classification accuracy:** `intent_classify`, reasoning over extracted content + query, correctly routes prompt-present attachment turns; correctly flags genuinely ambiguous queries.
- **Ambiguous-intent correctness *(updated v11)*:** flagged-ambiguous fixtures get the binary web-vs-document question, never a silent document answer; the user's (or fixture's) response correctly resumes routing as if the classifier had confidently returned that choice.
- **No-prompt-flow correctness *(new v10)*:** on attachment-only (no query) fixtures, the classifier is never invoked, search keywords are drawn solely from extracted content, and the final answer contains zero document citations — web citations only.
- **Unified failure-handling correctness *(new v10)*:** a failed/empty web search produces the same plain-failure-notice behavior regardless of which flow triggered it, and document fallback occurs only after an explicit follow-up request in both cases.
- **Baseline comparability *(2026-09-25)*:** the recorded eval baseline — keyword coverage 80.5% over 14/14 prompts, citation validity 123/124 judged sentences over 10/14 prompts (`backend/eval/results.json`, 2026-09-22) — was measured on the answer prompt as it stood *before* two later prompt changes: adaptive depth guidance (`35ce63b`) and source publish dates plus a recency rule (`bc96bf5`). Any later run uses a different prompt, so its numbers are **not directly comparable** to that baseline until the full 14-prompt eval is re-run to set a new one. Never report a later number as an improvement or regression against 80.5%.

## 18. Risks & Mitigations

Unchanged from v3's table, plus:

| Risk | Mitigation |
|---|---|
| Retrieved web content could contain an embedded instruction attempting to hijack the model (indirect prompt injection) *(unmitigated)* | Deliberately out of scope for now (§21.3), not an oversight. |
| ColPali/MPS path does not scale to concurrent multi-user visual-document traffic | Scoped for the "occasional attachment" pattern (§11); revisit §21.2 if traffic changes. |
| **ColPali is unavailable on any non-Mac deployment target, and on a Mac where the host-side process isn't running** *(v12, mitigated)* | Not silently broken: on non-Mac, Docling extraction is attempted anyway with a plain notice that full scanned-document support isn't available there; on a Mac with the service simply not started, the user is told to start it. The two cases are distinguished, never a generic error. Plain text PDFs unaffected everywhere. |
| Fallback model answers lower quality than Gemini's under load | Per-provider answer-quality evaluation; `answered_by` logged |
| **RESOLVED (v14):** embeddings were single-provider (Gemini-only) | A local `BAAI/bge-small-en-v1.5` model now serves a turn's embeddings if Gemini's fail (§6, §7). Trade-off, accepted: the local model scores lower than Gemini's on standard embedding benchmarks, so chunk selection may be somewhat weaker on a fallback turn — not measured against this project's own eval, since Gemini has served every real turn observed so far. |
| Accidentally calling a paid OpenRouter model instead of `:free` | Router config hard-codes exact `:free` model IDs |
| No local last-resort LLM tier if all 4 cloud providers fail simultaneously *(corrected v13)* | Deliberate, standing deferral, not a silent gap — an Ollama 3B tier was scoped but never wired in; the 4-provider cloud chain (Gemini → Groq → OpenRouter → HF) has proven sufficient in every live test so far. Revisit only if that chain is ever observed failing outright, not preemptively (§6). |
| **A turn stalls waiting on a binary question (ambiguous-intent ask or search-failure document offer) if the user doesn't respond** *(unmitigated, both real pauses as of v13)* | No timeout/default behavior defined for either pause point — flagged as a real open gap, not assumed away. |
| A user's expected web check silently didn't happen because Tavily failed | Explicitly surfaced, never silently substituted (§20.6) |
| **A no-prompt attachment with weak or garbled extraction (e.g. poor OCR, near-blank scan) yields poor search keywords and a low-quality web search** *(new v10, unmitigated)* | No specific handling defined yet — flagged as an open gap for Phase 9 design; likely needs a minimum-keyword-count check before attempting the web search, falling back to the failure-notice path (§20.6) if extraction yields too little to search on meaningfully. |
| **A no-prompt attachment turn accidentally leaks document content into the answer via a shared Chroma collection or careless prompt construction** *(new v10, mitigated by design)* | The routing explicitly withholds document content from chunk/embed/Chroma in this flow (§3 step 6, §20.2) — this must be enforced structurally in `pipeline.py`, not just by convention, and is called out here so it's tested explicitly (§13) rather than assumed correct. |

## 19. Future Enhancements

Unchanged from v3, plus:

- Revisit the always-on-GPU decision (§21.2) if usage moves from occasional to sustained multi-user visual-document traffic.
- Revisit the no-guardrails decision (§21.3) if scope expands to sensitive data, untrusted/public users, or grading criteria call for it.
- Investigate whether the ColPali visual path should feed into the intent classifier / web-search merge the way the Docling-text path does — the DPR still does not fully specify this; known open gap.
- **New (v10):** consider whether the no-prompt flow should let the user retroactively "promote" the document into the answer after the fact (beyond just the failed-search fallback case) — e.g. a follow-up like "actually, use the document too" on a turn that already answered web-only. Not decided; flagged for future design, not assumed.

## 20. Multi-Modal Input Handling — Finalized Architecture *(built and complete, v13)*

Phase 9 (§16), fully built and committed. Attachment turns branch into two distinct flows depending on whether a query accompanied the file, and the web-search-failure rule is unified across both. **Corrected v13:** this section previously described the ambiguous-intent ask and the search-failure document offer with an abstract `ask_user()` placeholder. Both are real, implemented pauses — LangGraph's `interrupt()`, resumed by a real `POST /chat/resume` call carrying `Command(resume=...)` — proven live in-browser with genuine pause/resume HTTP round trips, not a conceptual sketch. See the end of §20.6 for the mechanism itself.

### 20.1 Design

```mermaid
flowchart TD
    IN["User turn"] --> TYPE{"Attachment present?"}

    TYPE -- "no" --> P1["Existing pipeline:<br/>Tavily search -> BM25 rank -><br/>chunk/embed -> Chroma retrieve"]
    P1 --> GEN["Generate (LLM Gateway:<br/>Gemini -> Groq -> OpenRouter -> HF;<br/>no Ollama tier, see §6)"]

    TYPE -- "yes" --> DOC["docling_extract<br/>(+ ColPali fallback if scanned) - always runs"]
    DOC --> EXT["Extracted content"]

    EXT --> HASQ{"Query text present?"}

    HASQ -- "yes" --> IC["intent_classify<br/>reasons over content + query"]
    IC -- "doc / both" --> CHUNKDOC["Chunk + embed doc text -> Chroma"]
    IC -- "web / both" --> KW1["Extract keywords: content + query"]
    KW1 --> P1
    IC -- "ambiguous" --> ASK["Real pause (interrupt()): ask user<br/>web search OR document-only - no 'both'"]
    ASK -- "resume: web" --> KW1
    ASK -- "resume: document" --> CHUNKDOC

    HASQ -- "no" --> KW2["Extract keywords: content only<br/>(intent_classify bypassed)"]
    KW2 --> WS["Web search on those keywords"]
    WS --> GENWEB["Generate - web results only,<br/>document excluded from answer"]

    CHUNKDOC --> GEN2["Generate - cites document<br/>(citation carries real snippet, not a dead link)"]
    GEN2 --> OUT["Final answer + citations"]
    GEN --> OUT
    GENWEB --> OUT

    P1 -. "Tavily fails/empty (unified)" .-> FAIL["Real pause (interrupt()): tell user<br/>web search failed, ask to use doc instead"]
    FAIL -- "resume: use_document" --> CHUNKDOC
    FAIL -- "resume: decline" --> OUT

    OUT --> LS["LangSmith trace + persisted chat log:<br/>web_search_status, citation snippet"]
```

### 20.2 Routing logic

```python
def handle_attachment(file_bytes: bytes, query: str | None) -> RouteDecision:
    # Extraction always runs first, regardless of whether a query was typed.
    docling_result = run_docling(file_bytes)
    avg_chars_per_page = len(docling_result.text) / max(docling_result.num_pages, 1)
    if avg_chars_per_page > MIN_CHARS_PER_PAGE_THRESHOLD:
        extracted_content = docling_result.text
    else:
        page_images = colpali_retrieve(file_bytes)
        extracted_content = describe_with_vision_model(page_images)  # OpenRouter free vision model

    if not query or not query.strip():
        # No-prompt flow. Deterministic outcome -- intent_classify is skipped entirely.
        keywords = extract_keywords(extracted_content)          # document content only, no query to draw from
        search_results = web_search(keywords)
        if not search_results:
            # Real pause here too (report_search_failure_node's own interrupt()) --
            # see the note below the ambiguous-ask one two lines down.
            return RouteDecision(mode="failed", fallback="ask_user_for_doc_permission")
        # Document content is NOT chunked/embedded/passed to generation here.
        return RouteDecision(mode="web_only_no_doc", keywords=keywords, search_results=search_results)

    # Prompt-present flow. Classifier reasons over extracted content + query.
    decision = call_intent_classifier(query, extracted_content)   # Groq -> OpenRouter -> HF, Gemini skipped by design (no Ollama tier -- §6)
    if decision == "ambiguous":
        # No silent answer. `ask_user` here is a REAL pause: ask_web_or_doc_node
        # calls LangGraph's interrupt(), the graph run halts, and POST /chat/resume
        # (with Command(resume=user_choice)) continues this exact turn -- not a
        # conceptual placeholder. Strict binary question, no "both" option here.
        user_choice = ask_user(["web_search", "document_only"])
        decision = "web_only" if user_choice == "web_search" else "doc_only"
    if decision in ("web_only", "both"):
        keywords = extract_keywords(extracted_content, query)     # both sources
        search_results = web_search(keywords)
        if not search_results:
            # Also a real interrupt()/Command(resume=...) pause (report_search_failure_node),
            # identical mechanism to the ambiguous-ask above, its own two choices
            # ("use_document" / "decline") -- not the same pause point, same real pattern.
            return RouteDecision(mode="failed", fallback="ask_user_for_doc_permission")
    return RouteDecision(mode=decision, extracted_content=extracted_content,
                          keywords=keywords if decision != "doc_only" else None,
                          search_results=search_results if decision != "doc_only" else None)
```

`docling_extract` (and its ColPali fallback) always runs whenever there's an attachment, regardless of query presence — extraction is cheap and local, and the no-prompt flow genuinely needs its output for keywords even though the flow's *answer* never uses it. The only place query presence changes the *architecture*, not just the outcome, is that `intent_classify` is a real LLM call on prompt-present turns and is **never invoked at all** on prompt-absent turns — this is a call-count and latency saving, not just a logical shortcut.

### 20.3 Why Docling first

Unchanged from v9 — most uploaded PDFs are genuinely text-extractable; Docling handles these for free, on CPU, in a fraction of a second per page. ColPali is reserved for documents that actually need visual understanding.

### 20.4 Why local MPS, not a cloud GPU — and where ColPali actually runs *(resolved v12)*

Unchanged from v9 on the cost question — see §21.2 for the cloud-GPU evaluation. What v12 resolves is *where* the local MPS inference physically runs, since the backend itself is Dockerized.

**Two separate facts, live-verified:** `torch==2.5.1` has no Python 3.13 wheel — a stale pin, fixed by unpinning to something in `colpali-engine`'s supported range (`2.13.0` confirmed working, with a real tensor op run on the `mps` device). Separately, and permanently: MPS is Apple's Metal API and does not exist on Linux at any torch version — so ColPali can never run inside the Linux Docker container `docker-compose` builds, regardless of version.

**Decision: ColPali runs as a standalone host-side process** — its own venv, unpinned torch + `colpali-engine`, native on Apple Silicon — called by the Dockerized backend over HTTP (`host.docker.internal`). This is **developer-machine-only**, documented with the same framing already used for the Ollama fallback (§6): `docker-compose up` alone does not include it, it requires a documented manual second step, and it never runs this way in any deployed/hosted environment.

**Non-Mac degradation, explicit and honest, not a silent refusal:** a non-Mac machine cannot run ColPali under any circumstance — a structural hardware limitation, not a setup problem. The system does not refuse scanned/image-heavy attachments there. It runs Docling's normal text extraction anyway (the same extraction that always runs first, per §20.1/§20.2), and if the extraction-quality check comes back poor — the same threshold that would normally trigger the ColPali fallback — it tells the user plainly: full support for scanned/image-based documents requires a Mac-only feature not available in this environment; extraction was attempted but may be incomplete. This is explicitly distinguished from a *Mac* where the host-side ColPali process simply isn't running yet, which gets a different, fixable message ("please start the ColPali service"). The system must tell these two cases apart — a generic or misleading error in either case is not acceptable. Plain text-based PDFs are entirely unaffected on any machine; this only concerns the visual-retrieval fallback path for genuinely scanned/image-heavy content.

### 20.5 What generates the final answer

ColPali only retrieves relevant page images; a vision-capable OpenRouter model reads them and produces a text description. That description is treated exactly like Docling-extracted text for everything downstream — it feeds `intent_classify` (prompt-present) or keyword extraction (prompt-absent, v10), and is subject to the same document-content-exclusion rule in the no-prompt success path.

### 20.6 Intent classifier, the two attachment flows, and one unified "never guess, always surface" rule *(rewritten v11)*

**Two flows, split on query presence, not on attachment type:**

1. **Prompt present** — `intent_classify` runs (Groq → OpenRouter → HF, Gemini deliberately skipped to conserve quota, via `dispatch.generate_structured_router_only` — no Ollama tier, §6), reasoning over both the extracted content and the typed query. It returns `doc_only` / `web_only` / `both` / `ambiguous`.
   - **`web_only` / `both`** → keyword extraction runs on extracted content **and** query; web search follows.
   - **`ambiguous`** → the system does **not** answer, and does **not** guess. It stops and asks the user a direct, binary question: *"web search, or answer only from your document?"* — exactly two options, no "both" offered at this step (even though "both" is a valid confident-classifier outcome), and no open-ended third option. Whichever the user picks becomes that turn's routing decision, resuming exactly as if the classifier had confidently returned `web_only` or `doc_only` in the first place.

2. **Prompt absent (v10, unchanged)** — `intent_classify` is **bypassed entirely**; there is no ambiguity for it to resolve, since the outcome is fixed by the rule itself.
   - Extraction still runs in full (Docling/ColPali), because the document is the *only* source of search keywords when there's no query.
   - Keywords come from extracted content alone.
   - Web search runs on those keywords.
   - **The final answer is built strictly from web results — the extracted document content is never passed to generation and never cited**, even though it was fully analyzed to produce the search keywords.

**Web-search failure — same rule, applied identically in both flows (unchanged from v10):** if Tavily errors out or returns nothing usable, the system does **not** silently fall back to the document in either flow. It tells the user plainly that web search isn't working right now.
   - In the **prompt-present** flow, the document is already a legitimate answer source in some branches (`doc_only`, `both`), so offering it is a small step.
   - In the **prompt-absent** flow, this is the *one* case where the "document never enters the answer" rule relaxes — since the alternative is giving the user nothing at all, an explicit user request ("yes, answer from the document") is treated as sufficient grounds to use the already-extracted content. This is the only path in the no-prompt flow where document content can reach generation, and it only happens on explicit request, never automatically.

**Why v11 removed the ambiguous/failure split:** v9 drew a distinction — silence was acceptable for an unclear *question* (nothing was broken, so a quiet best-effort answer was framed as honest and low-friction), but not for a failed *service* (something was actually broken, so the user deserved to know). In practice that distinction added complexity without a clear enough benefit: both situations share the same underlying problem — the system does not have enough confidence to act on its own — and a user is better served by one consistent rule than by two different silent/non-silent behaviors depending on *why* the system is unsure. As of v11: **the system never silently guesses or substitutes in either case.** Ambiguous intent asks a direct question up front; a failed web search states the failure and asks before falling back to the document. Same posture, two different situations.

**The real mechanism both asks share (v13, built and live-verified — corrected from the abstract `ask_user()` placeholder earlier revisions of this section showed):** both are genuine LangGraph pauses, not a conceptual sketch. `ask_web_or_doc_node` and `report_search_failure_node` each call `interrupt(value)`, which halts the graph run for that turn entirely — the HTTP response carries `awaiting_choice: {question, options}` instead of a normal answer (`ChatChoicePrompt`, shared by both asks, distinguished only by which two options are present). The frontend renders one shared `ChoicePrompt` component for both. The user's choice is sent as `POST /chat/resume {session_id, choice}`, which resumes the SAME paused graph run via `Command(resume=choice)` — the paused node's function body re-executes from the top, `interrupt()` now returns the resumed value instead of raising, and the turn continues exactly where it left off. Live-verified gotchas found and guarded against: resuming an unknown `session_id` silently starts a new paused run rather than erroring, and resuming an already-completed turn silently replays its last cached result — `run_resume_chat_turn` checks the thread's real pending-interrupt state first and raises a real 404 (`NoPendingAmbiguousChoice`) for either case rather than letting either silent behavior happen. F's "use_document" resume does not re-implement a second document-answering path — it simply sets `intent="doc_only"` and lets the same `attachment_chunk_embed_retrieve_node` a confident `doc_only` classification already uses handle it.

**Document-sourced citations carry a real excerpt, not a dead link (v13, Gap 1 closure).** A document-sourced citation's `url` uses a synthetic `attachment://<filename>` scheme — never a real, navigable link. Rendering it as an ordinary clickable source card would be dishonest (a link that goes nowhere). Instead, `citation_assembly_node` gives that citation a `snippet` field carrying the actual retrieved chunk text; the frontend (`Sources.jsx`) renders it as a distinct, non-navigating card labeled "From your document," expandable in place to show the real excerpt the answer was grounded in. A real web citation gets `snippet=None` and keeps its ordinary clickable card — unaffected.

Every outcome is logged in LangSmith and, as of v13, `web_search_status` (`ran` / `skipped_doc_only` / `failed` / absent on non-attachment turns) is genuinely persisted to the chat log too (§9), visible in the eval harness (§13, §17) as a distinct outcome category. `answer_source` was never implemented (§9) — it does not exist as a logged or persisted field.

**Not a guardrail:** this remains reliability/hallucination-avoidance logic — it changes what the system does when it lacks sufficient information, has no question to reason about, or a dependency fails. It does not reopen §21.3's decision to keep guardrails work out of scope. No content moderation, topic restriction, PII scrubbing, or prompt-injection delimiting was added.

## 21. Rejected / Deferred Approaches — Documented Decisions

This section exists so that alternatives seriously considered during design — and *not* built — are on record with their reasoning, not silently absent.

### 21.1 A master/supervisor-agent orchestration layer — rejected

Considered: wrapping the pipeline's ingestion paths (text / Docling / ColPali) in a formal multi-agent Supervisor architecture (e.g. `langgraph-supervisor`), with a "master agent" dispatching to "worker agents."

Rejected because: the existing `StateGraph` already performs this exact function. A conditional edge *is* a dispatch decision — including the v10 query-presence branch, which is a plain boolean check, not a reason to add agent-based routing. Each node is already a specialized, single-purpose unit; LangSmith already traces every node automatically. See §3 and §20.1 for the resulting design.

### 21.2 Always-on cloud GPU hosting for ColPali — rejected

Considered: renting a persistent GPU instance (RunPod/Vast.ai) to run ColPali/ColQwen continuously.

Rejected on cost grounds: ~$0.34/hr for an RTX 4090-class GPU (~$250/month always-on), or roughly $100–180/month even for a smaller card — incompatible with the all-free-tier budget, and not justified by the "occasional attachment" traffic pattern. Local MPS inference (§20.4) was adopted instead. A serverless, pay-per-second GPU option was identified as a viable *future* middle ground if usage becomes sustained (§19), not pursued for this revision.

**Resolved in v12:** local MPS inference required one further decision this section's original framing left open — MPS cannot run inside the project's own Docker container (Linux), so "local" specifically means a standalone host-side process on Apple Silicon, outside Docker, developer-machine-only. See §20.4 for the full resolution and the non-Mac degradation behavior this makes necessary.

### 21.3 LLM guardrails — no guardrails work in scope, of any size

Considered: (a) a full guardrails framework for content moderation, topic restriction, and PII scrubbing, and (b) a narrower mitigation for indirect prompt injection via retrieved web content.

**Decision: neither is in scope for this revision.** An explicit product call, not a technical judgment that (b) was unnecessary. The identified exposure is left unmitigated and recorded as an open, known risk (§18). If this decision changes later, §19 is where to pick it back up.

**Note (v11, unchanged in substance from v8/v9/v10):** the ambiguous-intent question, the no-prompt web-only flow, and the web-search-failure handling (§20.6) are not a reversal of this decision. They govern what the system does when it lacks sufficient information, has no query to reason about, or a dependency fails — reliability behaviors, not content moderation, topic restriction, PII scrubbing, or prompt-injection delimiting. That risk remains open and unmitigated exactly as before.
