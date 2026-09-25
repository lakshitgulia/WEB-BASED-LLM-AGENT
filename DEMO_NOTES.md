# Demo notes

*Written 2026-09-25, after a full day of fixes and live verification. This is a practical reference for presenting the app — not a replacement for DPR.md (architecture) or README.md (setup).*

## What this is, in 5 lines

A conversational assistant that answers questions by searching the live web on every turn — never from the model's own training knowledge alone — and cites specific sources for specific claims. It remembers the conversation, so follow-up questions ("how long did that take?") resolve correctly against what was just discussed. It can also read an attached PDF or image and decide whether to answer from the document, the web, or both, asking the user directly if it's genuinely unsure rather than guessing. It's built to keep answering through real provider outages: four LLM providers for generation, two for embeddings, all on free tiers. Every architectural decision is documented in `DPR.md`.

## Before the demo: how to start it

```bash
cd backend && source venv/bin/activate && uvicorn app.main:app --reload   # terminal 1
cd frontend && npm run dev                                                # terminal 2
```

Confirm both are up: `curl http://localhost:8000/health` should return `{"status":"ok"}`, then open the frontend URL Vite prints. Redis must be running (`redis-cli ping` → `PONG`) — the app fails closed, not silently, if it isn't.

## The 5 demo questions (live-tested today, real answers, real citations)

1. **Time-sensitive:** *"What's the latest news on the Russia-Ukraine war?"* — shows the recency fix: every cited source was from September 2026, none of last week's year-stale-source problem.
2. **Historical:** *"What caused the fall of the Roman Empire?"* — a well-grounded, multi-cause, cleanly-cited answer with no duplicate citation markers.
3. **Follow-up, same session as #2:** *"How long did that take, from its peak to the final collapse?"* — proves conversational memory: it correctly resolved "that" and "its" to the Roman Empire from the prior turn, without being told again.
4. **Document-grounded (if a file is at hand):** attach any PDF and ask a question only that document could answer. The document-upload pipeline itself is covered by real automated tests today, not by a live click-through — see "Known limitations."
5. **A comparison question:** *"What are the environmental impacts of lithium mining compared to cobalt mining?"* — comparison phrasing routes through the "smart" tier (tries Gemini first); expect this one to be the slowest of the five.

**If a provider fails live:** the system is built to fall through automatically — Gemini → Groq → OpenRouter → Hugging Face for generation, Gemini → a local model for embeddings — so the honest move if an answer is slow is to say so and wait, not to refresh or resend. A resend on a slow-but-working turn just queues a second real request.

**What NOT to click:** nothing is intentionally half-finished, but two things are worth avoiding live: (a) don't rely on the sidebar's file-attach button working through browser automation tooling — it needs a real, manual file picker, which is exactly what a live demo naturally provides; (b) don't force a provider outage on stage to "prove" the fallback story — narrate it instead (see below), since forcing one spends real, shared API quota for a low-confidence payoff.

## What's live-verified vs mock-verified vs untested

**Live-verified today, in a real browser, against the real backend:**
- The stale-search-result fix (time-window filtering + newest-first ordering + per-source dates in the prompt).
- The duplicate `[1][1]` citation fix — none of today's 4 live answers showed one.
- Conversational memory / follow-up resolution.
- The sidebar fake-user removal and the live-updating, correctly-timezoned timestamps.
- The new `search_unavailable` error message, rendered correctly in the browser under a forced double-failure.
- The embedding provider chain's *download step* (verified against a fresh, isolated cache — see below), and the local model's *offline read-back* from that same cache.

**Mock-verified only (real tests, not yet observed live):**
- The 90-second "skip Gemini after a 5xx" window (`d1e6010`) — no real 503 happened to occur during today's live checks.
- The local embedding model actually serving a real user turn — Gemini served every real turn tested today; the fallback path was only exercised in a deliberately forced test.
- The "don't retry permanent errors" fix (Priority 3) — reproduced against the exact real error type seen live yesterday, but not re-triggered live today.
- A real Docker image build — Docker isn't installed on this machine, so the model-download Dockerfile step was verified by running the exact command against a fresh, isolated `$HOME`, then reading it back fully offline through the app's real runtime code. That's strong evidence, not the same as a verified build.

**Untested:**
- Whether Gemini itself (not just the backup providers) reliably states source dates and flags conflicting sources per the new recency prompt rule — every live recency check today happened to be answered by a backup provider.
- A live click-through of the document-upload flow — the backend's document pipeline (Docling extraction, the intent classifier, doc/web/both routing) is covered by its own real automated tests, but wasn't exercised through the real browser UI today; this session's browser-automation tooling has no way to drive a native file picker.

## Known limitations — stated plainly

- **The backup provider chain can take up to ~90 seconds in the worst case** (Groq and OpenRouter both failing, falling to Hugging Face's Qwen model, the slowest of the four). This is expected, not a bug; the alternative is failing the turn outright.
- **The 90-second Gemini-skip window is mock-verified only** (see above) — the mechanism is tested, but hasn't been watched firing on a real, live 503 today.
- **Gemini's own compliance with the new recency prompt rule (state dates, flag conflicts) is untested** — only backup-provider answers have been checked live so far.
- **The 80.5% keyword-coverage eval baseline predates two prompt changes made this week** (adaptive depth, then recency). It is not a current accuracy figure and should not be quoted as one until the 14-prompt eval is re-run.
- **Session/message timestamps depend on a frontend workaround, not a backend fix.** The backend's own datetimes are correctly UTC, but SQLite drops that timezone info on the round trip, so the API sends a timezone-marker-less string; the frontend now correctly treats it as UTC. The backend itself should be fixed to serialize timestamps with an explicit UTC offset, so this isn't a permanent frontend-side patch for a backend gap.
- **The `/chat/attachment` endpoint's frontend error handling drops the server's specific error message** — an attachment-flow user always sees a generic "Couldn't process the attachment" message, even for a case (like a spent daily quota) that has a real, specific, more helpful message available. The regular chat flow does not have this problem.
- **No authentication.** Every session is visible to whoever can reach the API — unchanged from the project's original scope, not a new gap.
- **Indirect prompt injection via retrieved web content remains an accepted, unmitigated risk** — a deliberate scope decision from the original DPR, not new today.

## Repo state

Confirmed clean, all tests passing, `.env`/`.env.example` untouched, as of the final check at the end of today's work — see the session's final summary for exact numbers and commit hashes.
