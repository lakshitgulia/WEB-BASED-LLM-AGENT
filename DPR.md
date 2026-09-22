# Conversational Web-Grounded RAG Assistant

*Detailed Project Report (DPR) · GenAI Internship Project · Originally authored September 2026 · Updated September 2026 (v12 — resolves the ColPali/torch open architecture question with a live-verified decision: ColPali runs as a standalone host-side process on Apple Silicon only, outside Docker, called over HTTP by the Dockerized backend; on any non-Mac machine, the system does not refuse scanned/image-heavy documents — it runs Docling's normal text extraction anyway and tells the user plainly that full scanned-document support isn't available in that environment, so results may be incomplete. Plain text-based PDFs are unaffected everywhere)*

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

Two capabilities are treated as first-class requirements rather than add-ons: **multi-request concurrency** and **conversational memory**. The system is built on **LangChain + LangGraph** for orchestration, **LangSmith** for observability, **Google Gemini (pooled, 2 keys) + Groq + OpenRouter + Hugging Face**, with a **local Ollama 3B model as absolute last resort**, behind a **LiteLLM Router** for reasoning and generation, **Tavily** for web search, and **Chroma** as the vector store. The frontend is a **custom React application** built from a Google Stitch design.

**Multi-modal input (v4/v5):** uploaded PDFs/images are handled by a **Docling-first, ColPali-fallback** hybrid — both implemented as ordinary conditional nodes inside the *same* `StateGraph` already powering the text pipeline, not a separate agent framework.

**v9:** attachment extraction runs *before* the doc-vs-web decision, not alongside it; the intent classifier reasons over the extracted content, not just the query; ask-don't-guess split into ambiguous-intent vs. failed-search behaviors; Ollama 3B confirmed as the last-resort fallback for classifier and generation.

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
- **Sequential extraction-then-classify (v9):** when a query accompanies the attachment, an LLM intent classifier reasons over the extracted content plus the query to decide doc-only / web-search / both / ambiguous. A local Ollama 3B model backs both the classifier's and the generator's absolute-last-resort tier. Full detail in §20.2, §20.6, §6.
- **The no-prompt attachment flow (v10):** an attachment with no accompanying query is always fully extracted, searched on document-derived keywords, and answered strictly from web results, bypassing the intent classifier entirely. Full detail in §20.2, §20.6.
- **New in v11 — ask, don't guess, unified:** on ambiguous intent, the system asks the user a direct binary question (web search or document-only) instead of silently answering from the document; this now behaves the same way as the failed-web-search rule — never guess or substitute silently, always surface the situation and let the user decide. Full detail in §20.6.
- **New in v12 — ColPali architecture resolved, non-Mac degradation defined:** ColPali runs as a standalone host-side process on Apple Silicon only, outside Docker, called over HTTP — developer-machine-only, never a deployment dependency. On any non-Mac machine, scanned/image-heavy attachments are not refused; Docling extraction is attempted anyway and the user is told plainly that full scanned-document support isn't available there, distinct from a Mac where the ColPali service simply isn't running. Full detail in §20.4, §21.2.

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

- Embeddings remain a direct Gemini call, not gateway-routed.

**Per-provider live verification, through the actual wired path (2026-09-22)** — each provider confirmed with a real call through `dispatch.generate_structured()` (not the standalone reachability check in `test_llm_gateway_live.py`, which only ever proved raw connectivity, not structured-output compliance through the real wiring):
- **Groq:** confirmed via a genuinely, not synthetically, exhausted Gemini quota falling through for real — real 200 from `groq/openai/gpt-oss-20b`, valid structured output.
- **OpenRouter:** confirmed via a real call isolated to the OpenRouter deployment — real 200 from `openrouter/nvidia/nemotron-3-super-120b-a12b:free`, valid structured output. This closes a real gap: it had previously only been checked in isolation, never through `dispatch.py`.
- **Hugging Face:** `meta-llama/Llama-3.1-8B-Instruct` was reachable but, checked the same way, consistently returned the JSON Schema itself instead of a filled-in instance — a real, reproducible structured-output failure, not fixed by a strengthened prompt. Replaced with `Qwen/Qwen2.5-72B-Instruct` (same providers, novita/featherless-ai/deepinfra, confirmed free — this HF account is not Pro), which passed the identical live check (both `StandaloneQuery` and the nested-object `AnswerWithCitations` schema) on the first attempt, no prompt tricks. **Known characteristic, not a problem to fix now:** at 72B parameters this is a substantially larger model than Groq's `openai/gpt-oss-20b` (20B) or the OpenRouter fallback — the last tier in the cascade is now the slowest one, so if this tier is ever actually invoked under real load, expect noticeably higher latency than the other two fallbacks.
- **Gemini:** the direct, unmodified success path — pending one clean live confirmation once today's quota resets (all 5 keys were genuinely exhausted, 20/20, at verification time); not forced. **Gemini's live success through the new wiring is accepted as proven by the unchanged underlying code path + unit tests confirming call order, pending one final live confirmation trace once quota resets — tracked as an open item, not a blocker to Phase 9.**

**Real quota math:** the actual Gemini free-tier limit is **20 `generateContent` calls per day per model, per Google Cloud project**, not per-minute. Keys pool into roughly (number configured) × 20/day since each comes from a separate Google Cloud project — currently 5 keys, ~100/day. `config.py`'s existing `GENERATION_QUOTA_PER_MINUTE` limiter needs a per-day limiter added — tracked as a Phase 7 item.

**Local Ollama 3B — absolute last-resort fallback tier:** a locally-installed **Ollama 3B parameter model**, appended *behind* the entire cloud chain, for two call sites: the intent classifier (prompt-present turns only, §20.2) and the main answer-generation call.

- **Generation order:** **Gemini → Groq → OpenRouter → Hugging Face**, then, only if all four fail, **Ollama (local, 3B)**.
- **Intent-classifier order:** **Groq → OpenRouter → Hugging Face** (Gemini deliberately skipped to conserve daily quota), then **Ollama (local, 3B)**. **Note (v10):** this chain is only ever invoked on prompt-present attachment turns — the no-prompt flow never calls the classifier, so it never touches this chain either, slightly reducing real-world call volume against the Groq/OpenRouter/HF pool.
- **Availability check:** runtime health check against the local Ollama daemon; silently skipped when absent — no error, no degraded-mode message.
- **Why this matters for deployment:** this project deploys to environments without Ollama installed. It is intentionally **not** added to `model_list`/the `Router` config shipped in `docker-compose.yml` — a separate, optional code path checked ahead of the final "all providers failed" error. The deployed system behaves identically for every user regardless of whether they personally have Ollama.

**Retry/rate-limiter ownership — RESOLVED (2026-09-22, "option (c)"):** `core/retry.py` and `core/rate_limiter.py` stay exactly as they were — Gemini-specific, untouched, unmodified — because Gemini traffic never reaches the LiteLLM `Router` at all (see the dispatch decision above). There is nothing to reconcile between the two systems: they never touch the same request. The Router's own retry/cooldown/rpm-tpm tracking applies only to Groq/OpenRouter/Hugging Face, where no pre-existing tracker or daily-project-cap concept exists for it to conflict with.

## 7. Technology Stack

| Layer | Library / Service | Role |
|---|---|---|
| Orchestration | `langchain`, `langgraph` | Pipeline definition, state management, conditional routing (text, multi-modal, and query-presence branches) |
| LLM Gateway | `litellm` (`Router`) | Multi-provider routing/failover — Gemini, Groq, OpenRouter, Hugging Face |
| LLM (text generation) | Gemini (`gemini-3.6-flash`) × 2, Groq, OpenRouter (`:free`), Hugging Face | Query contextualization, text answer synthesis |
| Embeddings | `langchain-google-genai` → `gemini-embedding-001` | Vectorizing text chunks and queries — direct Gemini call |
| Web search | `langchain-tavily` (Tavily) | Live top-10 web results |
| Keyword extraction | `yake` | Extracting key terms from the query; from extracted document content when a query is present and web-routed (§20.2); from extracted document content **alone** when no query is present (§20.2, v10) |
| Result ranking | `rank-bm25` | Scoring results/chunks against keywords |
| Vector store | `chromadb` (`langchain-chroma`) | Per-turn ephemeral collections — **never populated with document content in the no-prompt success path (v10)** |
| Document parsing | `docling` | CPU-local structured text/table extraction — always runs on any attachment, regardless of query presence |
| Visual retrieval | `colpali-engine==0.3.18` (ColPali / ColQwen), `torch` unpinned (`>=2.2.0,<2.14.0` per colpali-engine; `2.13.0` confirmed working with real MPS ops), Apple Silicon MPS | Late-interaction visual page-image retrieval for scanned/chart-heavy documents. Runs as a **standalone host-side process** (§20.4, v12), never inside Docker — developer-machine-only, called over HTTP by the Dockerized backend. On non-Mac machines, this path is unavailable and Docling extraction is attempted instead (§20.4) |
| Vision generation | An OpenRouter free vision-capable model | Reads ColPali-retrieved page images, produces a text description feeding into keyword extraction / `intent_classify` as applicable |
| Intent classifier | LLM call via the gateway (Groq → OpenRouter → HF → Ollama 3B, §6) | **Prompt-present attachment turns only (v10).** Reasons over extracted content + query. Decides document-only / web-search-only / both / ambiguous. Skipped entirely on prompt-absent turns. |
| Local LLM fallback | `ollama` (Python client) + a locally-installed **3B-parameter Ollama model**, developer's machine only | Absolute last-resort fallback for the classifier and generation calls if the entire cloud chain fails. Runtime-detected, silently skipped when absent |
| Chat history persistence | `langgraph-checkpoint-sqlite` | Short-term/session memory |
| Application data | SQLite, `SQLAlchemy` | Sessions, messages, citations, `answered_by`, `ingested_via`, `answer_source`, `web_search_status` |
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

Gemini ×2, Groq, OpenRouter, Hugging Face, Tavily, LangSmith. GitHub Models removed (§v7 note). No new external credential is required for multi-modal support — Docling and ColPali run locally; vision-generation reuses the existing OpenRouter key with a free vision-capable model ID. No credential is required for the intent classifier or Ollama fallback — the classifier reuses existing Groq/OpenRouter/HF keys, and Ollama is a local daemon with no API key.

## 9. Data Storage Architecture

Unchanged from v3, plus: the `messages` table records:
- `ingested_via`: `text` / `docling` / `colpali_vision`
- `answered_by`: which LLM provider generated the final answer
- **`answer_source`** *(new v10)*: `document` / `web` / `both` / `web_only_no_doc` — the last value specifically marks the v10 no-prompt-flow outcome, distinguishing it from a prompt-present `web_only` decision made by the classifier
- `web_search_status`: `ran` / `skipped_doc_only` / `failed` / `asked_ambiguous` *(new v11)* — unified across both flows as of v10, with the ambiguous-question state added in v11

**Known gap:** no migration tool in the project (`create_all()` only) — adding these columns will not apply to an existing dev database or Docker volume. Adopt a lightweight migration approach (e.g. Alembic) before Phase 8/9 schema changes land.

## 10. API Design

Current endpoint list:

| Endpoint | Method | Purpose |
|---|---|---|
| `/chat` | `POST` | Single prompt → `{answer, citations, sources_consulted, session_id}` |
| `/chat/batch` | `POST` | Multiple prompts, concurrent |
| `/chat/stream` | `POST` (SSE) | Streams pipeline status events (Extracting attachment → [Classifying intent, if a query was given] → Searching → Reading top results → Generating) then a final `done` event. Frontend's actual send path. |
| `/sessions` | `GET` | Lists all sessions |
| `/sessions/{id}/history` | `GET` | Full chat history for a session |
| `/sessions/{id}` | `DELETE` | Clears a session |
| `/health` | `GET` | Liveness/readiness |

**Not yet decided (Phase 9 open item):** which route(s) accept a file attachment, and whether the frontend must explicitly signal "no query text, file only" or whether an empty query string is sufficient. Response adds `ingested_via`, `answer_source`, and `web_search_status` (§9) on whichever route(s) are chosen.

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

## 15. Proposed Project Structure

```
websearch-rag/
├── backend/
│   ├── app/
│   │   ├── main.py                    # Phase 9 (planned): accepts file uploads — route TBD, see §10
│   │   ├── config.py
│   │   ├── schemas.py                 # Phase 9 (planned): + ingested_via, answer_source, web_search_status fields
│   │   ├── graph/
│   │   │   ├── state.py               # Phase 9 (planned): + attachment, docling_quality, extracted_content, has_query, intent fields
│   │   │   ├── nodes.py               # Phase 9 (planned): + docling_extract, colpali_retrieve, vision_generate,
│   │   │   │                            intent_classify (prompt-present only, v10), keyword_only_web_route (prompt-absent, v10),
│   │   │   │                            ask_web_or_doc (ambiguous case, v11 — replaces v10's answer_from_doc_with_note),
│   │   │   │                            report_search_failure (unified, v10)
│   │   │   └── pipeline.py            # Phase 9 (planned): + query-presence conditional edge after extraction (v10)
│   │   ├── services/
│   │   │   ├── keyword_extraction.py
│   │   │   ├── search_service.py
│   │   │   ├── ranking_service.py
│   │   │   ├── embedding_service.py
│   │   │   ├── contextualization_service.py
│   │   │   ├── llm_service.py
│   │   │   ├── llm_client.py
│   │   │   ├── docling_service.py     # PLANNED (Phase 9)
│   │   │   ├── colpali_service.py     # PLANNED (Phase 9)
│   │   │   ├── intent_classifier_service.py  # PLANNED — only invoked when a query accompanies the attachment (v10)
│   │   │   └── text_utils.py
│   │   ├── llm_gateway/                # PLANNED (Phase 8)
│   │   │   ├── router_config.py
│   │   │   ├── tier_selector.py
│   │   │   └── ollama_fallback.py      # PLANNED — runtime Ollama 3B availability check + call wrapper
│   │   ├── memory/
│   │   │   ├── checkpointer.py        # KNOWN DEFECT: sync SqliteSaver against an async graph — 500s under CHECKPOINTER_BACKEND=sqlite. Fix: AsyncSqliteSaver. Top Phase 7 priority.
│   │   │   └── chat_log.py            # Phase 8/9 (planned): + ingested_via, answered_by, answer_source, web_search_status — needs a migration tool first, see §9
│   │   └── core/
│   │       ├── concurrency.py
│   │       ├── cache.py
│   │       ├── rate_limiter.py        # Gemini-specific today; reconcile with LiteLLM Router before Phase 8
│   │       ├── retry.py               # Gemini-specific today; reconcile with LiteLLM Router before Phase 8
│   │       └── streaming.py
│   ├── eval/
│   │   └── run_eval.py                # 14-prompt keyword-coverage + LLM-judge harness
│   ├── tests/
│   ├── Dockerfile
│   └── requirements.txt               # Phase 8/9 (planned): + litellm, docling, colpali-engine, torch (version TBD), ollama (Python client — optional/dev-only)
├── frontend/
│   ├── src/
│   │   ├── components/                # Phase 9 (planned): + file-attach control supporting file-only (no-query) submission — blocked on a Stitch design pass, not yet done
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── index.html
│   └── package.json
├── docker-compose.yml                  # currently sets CHECKPOINTER_BACKEND=sqlite, hits the checkpointer defect above — do not sign off Phase 7 docker-compose verification until that's fixed
├── .env.example
├── DPR.md
└── README.md
```

**RESOLVED in v12 — was an open note on Phase 9's `torch==2.5.1` pin:** two separate facts, live-verified, not assumed. (1) `torch==2.5.1` genuinely has no Python 3.13 wheel — but this is only a stale pin; `torch==2.13.0` installs cleanly, has confirmed working MPS support, and satisfies `colpali-engine`'s own version constraint, so unpinning resolves it. (2) MPS is Apple's Metal API and cannot exist on Linux at any torch version — this is structural and permanent, not a version problem, so the multi-modal ColPali path can never run inside the Linux Docker container `docker-compose` builds, no matter which torch version is used. **Decision: ColPali runs as a standalone host-side process** (its own venv, unpinned torch + colpali-engine) on Apple Silicon only, called by the Dockerized backend over HTTP — developer-machine-only, documented the same way as the Ollama fallback (§6), never a deployment dependency. See §20.4 for the non-Mac degradation behavior.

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
| 8 — Multi-provider LLM gateway | LiteLLM Router, tier routing, Ollama 3B last-resort wiring, LangSmith multi-provider verification | ⚪ Scoped, not started |
| **9 — Multi-modal ingestion (updated v12)** | `docling_extract`/`colpali_retrieve`/`vision_generate` nodes, attachment-upload endpoint (must support file-only submission), quality-check routing, frontend file-attach UI, sequential `intent_classify` for prompt-present turns, the v10 no-prompt flow, the v11 ambiguous-ask flow, **plus (v12): ColPali as a resolved host-side process (Apple Silicon only, unpinned torch) and explicit non-Mac degradation (Docling attempted anyway, plain user-facing notice, distinct from a Mac where the service just isn't running)** | 🟡 **In progress** |

**Explicitly not a phase:** a supervisor-agent layer or a guardrails framework (§21).

## 17. Evaluation / Success Criteria

Unchanged from v3, plus:

- **Multi-modal routing accuracy:** Docling quality-check correctly routes text-extractable vs. visual/scanned documents (§13).
- **Intent-classification accuracy:** `intent_classify`, reasoning over extracted content + query, correctly routes prompt-present attachment turns; correctly flags genuinely ambiguous queries.
- **Ambiguous-intent correctness *(updated v11)*:** flagged-ambiguous fixtures get the binary web-vs-document question, never a silent document answer; the user's (or fixture's) response correctly resumes routing as if the classifier had confidently returned that choice.
- **No-prompt-flow correctness *(new v10)*:** on attachment-only (no query) fixtures, the classifier is never invoked, search keywords are drawn solely from extracted content, and the final answer contains zero document citations — web citations only.
- **Unified failure-handling correctness *(new v10)*:** a failed/empty web search produces the same plain-failure-notice behavior regardless of which flow triggered it, and document fallback occurs only after an explicit follow-up request in both cases.

## 18. Risks & Mitigations

Unchanged from v3's table, plus:

| Risk | Mitigation |
|---|---|
| Retrieved web content could contain an embedded instruction attempting to hijack the model (indirect prompt injection) *(unmitigated)* | Deliberately out of scope for now (§21.3), not an oversight. |
| ColPali/MPS path does not scale to concurrent multi-user visual-document traffic | Scoped for the "occasional attachment" pattern (§11); revisit §21.2 if traffic changes. |
| **ColPali is unavailable on any non-Mac deployment target, and on a Mac where the host-side process isn't running** *(v12, mitigated)* | Not silently broken: on non-Mac, Docling extraction is attempted anyway with a plain notice that full scanned-document support isn't available there; on a Mac with the service simply not started, the user is told to start it. The two cases are distinguished, never a generic error. Plain text PDFs unaffected everywhere. |
| Fallback model answers lower quality than Gemini's under load | Per-provider answer-quality evaluation; `answered_by` logged |
| Embeddings remain single-provider (Gemini-only) | Explicitly scoped out, tracked as an open gap |
| Accidentally calling a paid OpenRouter model instead of `:free` | Router config hard-codes exact `:free` model IDs |
| Ollama fallback silently absent in most deployments | Deliberate — runtime-detected, skipped without error when absent (§6) |
| **A turn stalls waiting on the ambiguous-intent question if the user doesn't respond** *(new v11, unmitigated)* | No timeout/default behavior defined yet for an unanswered binary question — flagged as an open gap for Phase 9 design, not assumed away. |
| A user's expected web check silently didn't happen because Tavily failed | Explicitly surfaced, never silently substituted (§20.6) |
| **A no-prompt attachment with weak or garbled extraction (e.g. poor OCR, near-blank scan) yields poor search keywords and a low-quality web search** *(new v10, unmitigated)* | No specific handling defined yet — flagged as an open gap for Phase 9 design; likely needs a minimum-keyword-count check before attempting the web search, falling back to the failure-notice path (§20.6) if extraction yields too little to search on meaningfully. |
| **A no-prompt attachment turn accidentally leaks document content into the answer via a shared Chroma collection or careless prompt construction** *(new v10, mitigated by design)* | The routing explicitly withholds document content from chunk/embed/Chroma in this flow (§3 step 6, §20.2) — this must be enforced structurally in `pipeline.py`, not just by convention, and is called out here so it's tested explicitly (§13) rather than assumed correct. |

## 19. Future Enhancements

Unchanged from v3, plus:

- Revisit the always-on-GPU decision (§21.2) if usage moves from occasional to sustained multi-user visual-document traffic.
- Revisit the no-guardrails decision (§21.3) if scope expands to sensitive data, untrusted/public users, or grading criteria call for it.
- Investigate whether the ColPali visual path should feed into the intent classifier / web-search merge the way the Docling-text path does — the DPR still does not fully specify this; known open gap.
- **New (v10):** consider whether the no-prompt flow should let the user retroactively "promote" the document into the answer after the fact (beyond just the failed-search fallback case) — e.g. a follow-up like "actually, use the document too" on a turn that already answered web-only. Not decided; flagged for future design, not assumed.

## 20. Multi-Modal Input Handling — Finalized Architecture (v10)

Designed and scoped as Phase 9 (§16). As of v10, attachment turns branch into two distinct flows depending on whether a query accompanied the file, and the web-search-failure rule is unified across both.

### 20.1 Design

```mermaid
flowchart TD
    IN["User turn"] --> TYPE{"Attachment present?"}

    TYPE -- "no" --> P1["Existing pipeline:<br/>Tavily search -> BM25 rank -><br/>chunk/embed -> Chroma retrieve"]
    P1 --> GEN["Generate (LLM Gateway:<br/>Gemini/Groq/OpenRouter/HF/Ollama 3B)"]

    TYPE -- "yes" --> DOC["docling_extract<br/>(+ ColPali fallback if scanned) - always runs"]
    DOC --> EXT["Extracted content"]

    EXT --> HASQ{"Query text present?"}

    HASQ -- "yes" --> IC["intent_classify<br/>reasons over content + query"]
    IC -- "doc / both" --> CHUNKDOC["Chunk + embed doc text -> Chroma"]
    IC -- "web / both" --> KW1["Extract keywords: content + query"]
    KW1 --> P1
    IC -- "ambiguous (v11)" --> ASK["Ask user: web search OR<br/>document-only - pick one, no 'both'"]
    ASK -- "user picks web" --> KW1
    ASK -- "user picks document" --> CHUNKDOC

    HASQ -- "no (v10)" --> KW2["Extract keywords: content only<br/>(intent_classify bypassed)"]
    KW2 --> WS["Web search on those keywords"]
    WS --> GENWEB["Generate - web results only,<br/>document excluded from answer"]

    CHUNKDOC --> GEN2["Generate - cites document"]
    GEN2 --> OUT["Final answer + citations"]
    GEN --> OUT
    GENWEB --> OUT

    P1 -. "Tavily fails/empty (unified v10)" .-> FAIL["Tell user web search failed;<br/>offer doc fallback ONLY if user explicitly asks"]
    FAIL --> OUT

    OUT --> LS["LangSmith trace: ingested_via,<br/>answered_by, answer_source, web_search_status"]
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
        # v10: no-prompt flow. Deterministic outcome -- intent_classify is skipped entirely.
        keywords = extract_keywords(extracted_content)          # document content only, no query to draw from
        search_results = web_search(keywords)
        if not search_results:
            return RouteDecision(mode="failed", fallback="ask_user_for_doc_permission")
        # Document content is NOT chunked/embedded/passed to generation here.
        return RouteDecision(mode="web_only_no_doc", keywords=keywords, search_results=search_results)

    # v9: prompt-present flow. Classifier reasons over extracted content + query.
    decision = call_intent_classifier(query, extracted_content)   # Groq -> OpenRouter -> HF -> Ollama 3B, skips Gemini
    if decision == "ambiguous":
        # v11: no silent answer. Ask a strict binary question, no "both" option here.
        user_choice = ask_user(["web_search", "document_only"])
        decision = "web_only" if user_choice == "web_search" else "doc_only"
    if decision in ("web_only", "both"):
        keywords = extract_keywords(extracted_content, query)     # v9: both sources
        search_results = web_search(keywords)
        if not search_results:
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

1. **Prompt present** — `intent_classify` runs (Groq → OpenRouter → HF → Ollama 3B, Gemini deliberately skipped to conserve quota), reasoning over both the extracted content and the typed query. It returns `doc_only` / `web_only` / `both` / `ambiguous`.
   - **`web_only` / `both`** → keyword extraction runs on extracted content **and** query; web search follows.
   - **`ambiguous` *(changed v11)*** → the system does **not** answer, and does **not** guess. It stops and asks the user a direct, binary question: *"web search, or answer only from your document?"* — exactly two options, no "both" offered at this step (even though "both" is a valid confident-classifier outcome), and no open-ended third option. Whichever the user picks becomes that turn's routing decision, resuming exactly as if the classifier had confidently returned `web_only` or `doc_only` in the first place.

2. **Prompt absent (v10, unchanged)** — `intent_classify` is **bypassed entirely**; there is no ambiguity for it to resolve, since the outcome is fixed by the rule itself.
   - Extraction still runs in full (Docling/ColPali), because the document is the *only* source of search keywords when there's no query.
   - Keywords come from extracted content alone.
   - Web search runs on those keywords.
   - **The final answer is built strictly from web results — the extracted document content is never passed to generation and never cited**, even though it was fully analyzed to produce the search keywords.

**Web-search failure — same rule, applied identically in both flows (unchanged from v10):** if Tavily errors out or returns nothing usable, the system does **not** silently fall back to the document in either flow. It tells the user plainly that web search isn't working right now.
   - In the **prompt-present** flow, the document is already a legitimate answer source in some branches (`doc_only`, `both`), so offering it is a small step.
   - In the **prompt-absent** flow, this is the *one* case where the "document never enters the answer" rule relaxes — since the alternative is giving the user nothing at all, an explicit user request ("yes, answer from the document") is treated as sufficient grounds to use the already-extracted content. This is the only path in the no-prompt flow where document content can reach generation, and it only happens on explicit request, never automatically.

**Why v11 removes the ambiguous/failure split:** v9 drew a distinction — silence was acceptable for an unclear *question* (nothing was broken, so a quiet best-effort answer was framed as honest and low-friction), but not for a failed *service* (something was actually broken, so the user deserved to know). In practice that distinction added complexity without a clear enough benefit: both situations share the same underlying problem — the system does not have enough confidence to act on its own — and a user is better served by one consistent rule than by two different silent/non-silent behaviors depending on *why* the system is unsure. As of v11: **the system never silently guesses or substitutes in either case.** Ambiguous intent asks a direct question up front; a failed web search states the failure and asks before falling back to the document. Same posture, two different situations.

Every outcome is logged (`answer_source`: `document` / `web` / `both` / `web_only_no_doc`; `web_search_status`: `ran` / `skipped_doc_only` / `failed` / `asked_ambiguous` *(new v11)*) and traced in LangSmith, visible in the eval harness (§13, §17) as distinct outcome categories.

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
