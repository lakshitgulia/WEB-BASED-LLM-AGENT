"""Answer-quality evaluation harness — DPR §12/§16.

Runs a fixed set of real prompts through the LIVE pipeline (real Tavily
search, real Gemini generation — no mocks) and scores two things:

  (a) Keyword/topic coverage: for each keyword YAKE actually extracted
      from that prompt's (contextualized) query, does the generated
      answer substantively mention it? A keyword counts as covered if at
      least half of its significant (len > 2) word tokens appear
      case-insensitively in the answer text.

  (b) Citation validity: for every [n] citation marker in the answer, is
      the sentence it's attached to actually supported by the retrieved
      chunk it cites? Judged by a separate Gemini call per citation (an
      LLM-as-judge pattern — the standard way to check semantic support
      when a real ground-truth label doesn't exist), not by keyword
      overlap, since "supported" is a semantic relationship a
      string-overlap heuristic can't reliably tell apart from "merely
      mentions similar words."

Target: >=85% on both, aggregated across the whole prompt set (DPR §16).

Usage (from backend/, with a real .env — GOOGLE_API_KEY, TAVILY_API_KEY):
    python -m eval.run_eval
Writes eval/results_<timestamp>.json with full per-prompt detail alongside
the printed summary, so the numbers below are reproducible, not asserted.
"""

import asyncio
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel, Field  # noqa: E402

from app.graph.pipeline import run  # noqa: E402
from app.memory import chat_log  # noqa: E402
from app.services.llm_client import build_structured_llm, invoke_structured  # noqa: E402
from app.services.text_utils import tokenize  # noqa: E402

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

_CITATION_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class CitationJudgment(BaseModel):
    supported: bool = Field(description="True only if the excerpt genuinely supports the claim.")
    reason: str = Field(description="One short sentence explaining the verdict.")


_JUDGE_PROMPT = (
    "You are a strict fact-checking judge for a RAG system's citations.\n"
    "Given a CLAIM (one sentence from a generated answer) and the EXCERPT it "
    "was cited to, decide whether the EXCERPT actually supports the CLAIM. "
    "supported=true only if the excerpt genuinely contains information "
    "backing the claim — not merely related words or topic overlap.\n\n"
    "CLAIM:\n{claim}\n\n"
    "EXCERPT:\n{excerpt}\n"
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


def _sentences_by_citation_index(answer: str) -> dict[int, str]:
    """Map each citation index appearing in the answer to the sentence it
    appears in (last sentence wins if an index is cited more than once —
    good enough for a spot-check judge, not meant to be exhaustive).
    """
    mapping: dict[int, str] = {}
    for sentence in _SENTENCE_SPLIT_RE.split(answer):
        for match in _CITATION_MARKER_RE.finditer(sentence):
            for n in match.group(1).split(","):
                mapping[int(n.strip())] = sentence.strip()
    return mapping


async def citation_validity(answer: str, citations, retrieved_chunks, judge_llm) -> tuple[float, list[dict]]:
    sentence_by_index = _sentences_by_citation_index(answer)
    details = []
    for citation in citations:
        chunk = next((c for c in retrieved_chunks if c.url == citation.url), None)
        claim = sentence_by_index.get(citation.index, "(citation index not found in answer text)")
        if chunk is None:
            details.append(
                {"index": citation.index, "url": citation.url, "supported": False, "reason": "no matching retrieved chunk found"}
            )
            continue
        judgment = await asyncio.to_thread(
            invoke_structured, judge_llm, _JUDGE_PROMPT.format(claim=claim, excerpt=chunk.text)
        )
        details.append(
            {
                "index": citation.index,
                "url": citation.url,
                "claim": claim,
                "supported": judgment.supported,
                "reason": judgment.reason,
            }
        )
    score = sum(1 for d in details if d["supported"]) / len(details) if details else 1.0
    return score, details


async def evaluate_prompt(prompt: str, judge_llm) -> dict:
    session_id = chat_log.ensure_session(title=f"[eval] {prompt[:50]}")
    turn_id = uuid.uuid4().hex
    try:
        state = await run(prompt, session_id=session_id, turn_id=turn_id)

        kw_score, kw_details = keyword_coverage(state["keywords"], state["answer"])
        cit_score, cit_details = await citation_validity(
            state["answer"], state["citations"], state["retrieved_chunks"], judge_llm
        )
    finally:
        # Eval turns are throwaway — don't leave them (or, when run() fails
        # mid-turn, an empty orphan row) in the real dev database.
        chat_log.delete_session(session_id)

    return {
        "prompt": prompt,
        "session_id": session_id,
        "keywords": state["keywords"],
        "answer": state["answer"],
        "num_citations": len(state["citations"]),
        "keyword_coverage_score": kw_score,
        "keyword_coverage_detail": kw_details,
        "citation_validity_score": cit_score,
        "citation_validity_detail": cit_details,
    }


async def main():
    judge_llm = build_structured_llm(CitationJudgment)

    results = []
    for i, prompt in enumerate(TEST_PROMPTS, start=1):
        print(f"[{i}/{len(TEST_PROMPTS)}] running: {prompt}", flush=True)
        try:
            result = await evaluate_prompt(prompt, judge_llm)
        except Exception as exc:
            print(f"    FAILED: {exc!r}", flush=True)
            result = {"prompt": prompt, "error": repr(exc)}
        results.append(result)
        kw = result.get("keyword_coverage_score")
        cit = result.get("citation_validity_score")
        print(f"    keyword_coverage={kw} citation_validity={cit}", flush=True)

    scored = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]

    agg_keyword = sum(r["keyword_coverage_score"] for r in scored) / len(scored) if scored else 0.0
    agg_citation = sum(r["citation_validity_score"] for r in scored) / len(scored) if scored else 0.0

    print("\n" + "=" * 60)
    print(f"Prompts run: {len(results)}  (scored: {len(scored)}, failed: {len(failed)})")
    print(f"Aggregate keyword/topic coverage: {agg_keyword:.1%}  (target >=85%)")
    print(f"Aggregate citation validity:      {agg_citation:.1%}  (target >=85%)")
    print("=" * 60)

    out_path = Path(__file__).parent / f"results_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.write_text(
        json.dumps(
            {
                "aggregate_keyword_coverage": agg_keyword,
                "aggregate_citation_validity": agg_citation,
                "prompts_run": len(results),
                "prompts_failed": len(failed),
                "results": results,
            },
            indent=2,
            default=str,
        )
    )
    print(f"Full detail written to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
