"""Answer-quality evaluation harness — DPR §12/§17.

Runs a fixed set of real prompts through the LIVE pipeline (real Tavily
search, real Gemini generation — no mocks) and scores two things:

  (a) Keyword/topic coverage — ALL prompts. For each keyword YAKE actually
      extracted from the prompt's query, does the generated answer mention
      it? A keyword counts as covered if at least half of its significant
      (len > 2) word tokens appear case-insensitively in the answer.
      Costs no LLM call beyond the generation itself. It is a LEXICAL check
      (does the answer use the term), not a judgment that it was addressed
      substantively; answer length is recorded alongside as a detail proxy.

  (b) Citation validity — a fixed SAMPLE of prompts (JUDGED below), or every
      prompt with --judge all when the day's budget allows.
      Every sentence carrying [n] markers is judged, in ONE batched Gemini
      call per prompt, against the union of the retrieved chunks from every
      source that sentence cites. Judging a sentence against all of its
      cited sources' chunks (not one chunk per marker) matters: an answer
      built from a source's several chunks, or one sentence citing two
      sources, is otherwise scored as unsupported by construction.

BUDGET: the free tier allows 20 generateContent calls/day per key (DPR §6) and
every call here — generation and judging — draws on the same pooled counters
(app/services/gemini_key_pool.py). So the run is sized to the budget rather than
fixed: judged prompts run first (2 calls each: generation + 1 batched
judge), then the rest (1 call each), stopping when fewer than --reserve calls
would remain. Results accumulate in eval/results.json across invocations, and
finished prompts are skipped on the next run — the full 14 completes over as
many days as the budget needs, never re-spending calls on finished prompts
(except a prompt finished without judging, which --judge all re-runs once).

Target: >=85% on both aggregates (DPR §17).

Usage (from backend/, real .env with GOOGLE_API_KEY + TAVILY_API_KEY, Redis up):
    python -m eval.run_eval [--reserve N] [--fresh] [--judge {sample,all}]
"""

import argparse
import asyncio
import json
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel, Field  # noqa: E402

from app.core.rate_limiter import DailyQuotaExceeded  # noqa: E402
from app.graph.pipeline import run  # noqa: E402
from app.memory import chat_log  # noqa: E402
from app.memory.checkpointer import close_checkpointer  # noqa: E402
from app.services.gemini_key_pool import get_key_pool  # noqa: E402
from app.services.llm_client import build_structured_llm, invoke_structured  # noqa: E402
from app.services.text_utils import tokenize  # noqa: E402

RESULTS_PATH = Path(__file__).parent / "results.json"

# Circuit breaker: Google counts a request it answers with a 503 against the
# daily quota, and a 503 never switches keys, so an outage plus a harness that
# keeps feeding it prompts drains a key's whole day (all 20 units of one key
# went on 10 failed prompts on 2026-09-20). Stop after a few failures in a row.
MAX_CONSECUTIVE_FAILURES = 3
FAILURE_COOLDOWN_SECONDS = 30

TEST_PROMPTS = [
    "What are the health benefits of intermittent fasting?",
    "How does the James Webb Space Telescope work?",
    "What caused the 2008 financial crisis?",
    "What are the main differences between Python and Rust for backend development?",
    "How is climate change affecting coral reefs?",
    "What happened in the Cuban Missile Crisis?",
    "What are the latest advancements in solid-state EV batteries?",
    "How does the human immune system fight viral infections?",
    "What are the rules and scoring system of cricket?",
    "What is the current state of nuclear fusion energy research?",
    "How did the Roman Empire fall?",
    "What are the best practices for securing a REST API?",
    "What is CRISPR gene editing and how does it work?",
    "What are the economic effects of remote work on cities?",
]

# Indexes into TEST_PROMPTS that also get the LLM-judge citation check. Index 1
# (JWST) is the prompt that scored citation validity 0.0 in the aborted
# 2026-09-17 run, kept in the sample so that result can be diagnosed.
JUDGED = {0, 1, 5, 11}

_CITATION_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A sentence ends at ./!/? followed by a capital, quote, bracket or digit — NOT
# at "U.S. shores" or "10 a.m. to 7 p.m.", whose lowercase continuation would
# otherwise split the sentence into judged fragments (seen 2026-09-19).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")


class SentenceVerdict(BaseModel):
    id: int = Field(description="The CLAIM number this verdict is for.")
    supported: bool = Field(description="True only if the excerpts together genuinely support the whole claim.")
    reason: str = Field(description="One short sentence explaining the verdict.")


class BatchJudgment(BaseModel):
    verdicts: list[SentenceVerdict]


_JUDGE_PROMPT = (
    "You are a strict fact-checking judge for a RAG system's citations.\n"
    "Below are numbered CLAIMS from a generated answer. Each is followed by the "
    "EXCERPTS from every source it cites. For each claim decide whether the "
    "excerpts, taken TOGETHER, genuinely support it — not merely share related "
    "words or topic. supported=true only if the excerpts contain the information "
    "the claim asserts. Return one verdict per claim, using the claim's number.\n\n"
    "{items}"
)


def keyword_coverage(keywords: list[str], answer: str) -> tuple[float, list[dict]]:
    answer_tokens = set(tokenize(answer))
    details = []
    for kw in keywords:
        kw_tokens = [t for t in tokenize(kw) if len(t) > 2]
        if not kw_tokens:
            covered = True
            ratio = 1.0
        else:
            matched = sum(1 for t in kw_tokens if t in answer_tokens)
            ratio = matched / len(kw_tokens)
            covered = ratio >= 0.5
        details.append({"keyword": kw, "covered": covered, "token_match_ratio": round(ratio, 2)})
    score = sum(1 for d in details if d["covered"]) / len(details) if details else 1.0
    return score, details


def cited_sentences(answer: str, citations, retrieved_chunks) -> list[dict]:
    """Every sentence with [n] markers, plus the retrieved chunks of every
    source it cites (deduplicated, in retrieval order). `structural_problem`
    is set when a marker points at no citation, or a cited source has no
    retrieved chunk — those can't be supported by construction, no judge needed.
    """
    url_by_index = {c.index: c.url for c in citations}
    sentences = []
    for sentence in (s.strip() for s in _SENTENCE_SPLIT_RE.split(answer)):
        indexes = [int(n) for match in _CITATION_MARKER_RE.finditer(sentence) for n in match.group(1).split(",")]
        if not indexes:
            continue
        urls = [url_by_index[i] for i in indexes if i in url_by_index]
        excerpts = [c.text for c in retrieved_chunks if c.url in urls]
        problem = None
        if len(urls) < len(indexes):
            problem = "marker points at a citation that doesn't exist"
        elif not excerpts:
            problem = "cited source has no retrieved chunk"
        sentences.append({"claim": sentence, "cited_indexes": indexes, "cited_urls": urls, "excerpts": excerpts, "structural_problem": problem})
    return sentences


def judge_sentences(sentences: list[dict], judge_llm) -> None:
    """One batched judge call for every sentence that could be judged; fills
    in `supported` and `reason` on each sentence dict.
    """
    judgeable = [s for s in sentences if not s["structural_problem"]]
    for s in sentences:
        if s["structural_problem"]:
            s["supported"], s["reason"] = False, s["structural_problem"]
    if not judgeable:
        return
    items = "\n\n".join(
        f"CLAIM {n}: {s['claim']}\n" + "\n".join(f"  EXCERPT: {e}" for e in s["excerpts"])
        for n, s in enumerate(judgeable, start=1)
    )
    verdicts = {v.id: v for v in invoke_structured(judge_llm, _JUDGE_PROMPT.format(items=items)).verdicts}
    for n, s in enumerate(judgeable, start=1):
        verdict = verdicts.get(n)
        s["supported"] = bool(verdict and verdict.supported)
        s["reason"] = verdict.reason if verdict else "judge returned no verdict for this claim"


async def evaluate_prompt(prompt: str, judged: bool, judge_llm) -> dict:
    session_id = chat_log.ensure_session(title=f"[eval] {prompt[:50]}")
    try:
        # gemini_only=True: scored numbers must reflect Gemini alone, never a
        # Phase 8 gateway fallback to Groq/OpenRouter/HF (see app/graph/state.py).
        state = await run(prompt, session_id=session_id, turn_id=uuid.uuid4().hex, gemini_only=True)
    finally:
        # Eval turns are throwaway — don't leave them (or, when run() fails
        # mid-turn, an empty orphan row) in the real dev database.
        chat_log.delete_session(session_id)

    kw_score, kw_details = keyword_coverage(state["keywords"], state["answer"])
    result = {
        "prompt": prompt,
        "keywords": state["keywords"],
        "answer": state["answer"],
        "answer_words": len(state["answer"].split()),
        "num_citations": len(state["citations"]),
        "keyword_coverage_score": kw_score,
        "keyword_coverage_detail": kw_details,
        "retrieved_chunk_urls": [c.url for c in state["retrieved_chunks"]],
    }
    if judged:
        sentences = cited_sentences(state["answer"], state["citations"], state["retrieved_chunks"])
        judge_sentences(sentences, judge_llm)
        result["citation_sentences"] = sentences
        result["citation_validity_score"] = (
            sum(s["supported"] for s in sentences) / len(sentences) if sentences else None
        )
    return result


def _load(fresh: bool) -> dict:
    if not fresh and RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {}


def _save(results: dict) -> None:
    RESULTS_PATH.write_text(json.dumps(results, indent=2))


def _summarize(results: dict) -> None:
    done = [r for r in results.values() if "error" not in r]
    judged = [r for r in done if r.get("citation_validity_score") is not None]
    print("\n" + "=" * 62)
    print(f"Prompts completed: {len(done)}/{len(TEST_PROMPTS)}   (errors: {sum('error' in r for r in results.values())})")
    if done:
        agg_kw = sum(r["keyword_coverage_score"] for r in done) / len(done)
        words = sum(r["answer_words"] for r in done) / len(done)
        print(f"Keyword/topic coverage: {agg_kw:.1%} over {len(done)} prompts   (target >=85%)   mean answer length {words:.0f} words")
    if judged:
        sentences = [s for r in judged for s in r["citation_sentences"]]
        supported = sum(s["supported"] for s in sentences)
        print(f"Citation validity:      {supported / len(sentences):.1%} = {supported}/{len(sentences)} cited sentences over {len(judged)} judged prompts   (target >=85%)")
    print("=" * 62)


def pending_prompts(results: dict, judged: set[int]) -> list[int]:
    """Indexes still to run, judged ones first: never run or failed, or (for a
    prompt that should be judged) finished earlier without its citation check.
    """
    def needs_run(i: int) -> bool:
        done = results.get(TEST_PROMPTS[i])
        return not done or "error" in done or (i in judged and "citation_sentences" not in done)

    return sorted((i for i in range(len(TEST_PROMPTS)) if needs_run(i)), key=lambda i: (i not in judged, i))


async def main(reserve: int, fresh: bool, judge: str = "sample") -> None:
    pool = get_key_pool()
    results = _load(fresh)
    judge_llm = build_structured_llm(BatchJudgment)

    judged_set = set(range(len(TEST_PROMPTS))) if judge == "all" else JUDGED
    pending = pending_prompts(results, judged_set)
    print(f"{len(TEST_PROMPTS) - len(pending)}/{len(TEST_PROMPTS)} prompts already done; today's remaining generation budget: "
          f"{pool.remaining()}/{pool.capacity} (keeping {reserve} in reserve)")

    consecutive_failures = 0
    try:
        for i in pending:
            prompt, judged = TEST_PROMPTS[i], i in judged_set
            cost = 2 if judged else 1
            if pool.remaining() - cost < reserve:
                print(f"Stopping before prompt {i + 1}: it needs {cost} call(s) and only "
                      f"{pool.remaining()} remain today with {reserve} reserved. Re-run after the daily reset to finish.")
                break
            print(f"[{i + 1}/{len(TEST_PROMPTS)}] {'(judged) ' if judged else ''}{prompt}", flush=True)
            try:
                results[prompt] = await evaluate_prompt(prompt, judged, judge_llm)
            except DailyQuotaExceeded as exc:
                print(f"    DAILY QUOTA EXHAUSTED — stopping: {exc.user_message}")
                break
            except Exception as exc:
                print(f"    FAILED: {exc!r}", flush=True)
                if "error" in results.get(prompt, {"error": True}):  # never replace an earlier good result with a failure
                    results[prompt] = {"prompt": prompt, "error": repr(exc)}
                consecutive_failures += 1
                _save(results)
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print(f"Stopping: {consecutive_failures} prompts in a row failed, so Gemini looks unavailable. Google charges "
                          "failed requests (e.g. 503s) to the daily quota, so carrying on would only burn it. Re-run later.")
                    break
                await asyncio.sleep(FAILURE_COOLDOWN_SECONDS)
                continue
            consecutive_failures = 0
            _save(results)
            r = results[prompt]
            print(f"    keyword_coverage={r['keyword_coverage_score']:.2f} words={r['answer_words']} "
                  f"citation_validity={r.get('citation_validity_score')}", flush=True)
    finally:
        _save(results)
        await close_checkpointer()
    _summarize(results)
    print(f"Full per-prompt detail: {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reserve", type=int, default=6, help="generation calls to leave untouched today for other live work (default 6)")
    parser.add_argument("--fresh", action="store_true", help="ignore eval/results.json and start over")
    parser.add_argument("--judge", choices=("sample", "all"), default="sample", help="citation-judge the fixed sample (default) or every prompt")
    args = parser.parse_args()
    asyncio.run(main(args.reserve, args.fresh, args.judge))
