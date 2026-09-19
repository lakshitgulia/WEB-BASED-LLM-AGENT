from app.schemas import AnswerWithCitations

# Single, reviewable location for every prompt template this service uses.
#
# Written to meet DPR's answer-quality bar (keyword/topic coverage + citation
# validity, both >=85% — scored by backend/eval/run_eval.py). NOTE: that bar
# has NOT been demonstrated yet — the eval harness has never completed a
# full run (see DPR §16 Phase 7 status); this prompt is unvalidated against
# it. It requires the answer to work through the extracted keywords and use
# the retrieved material in depth, while keeping every claim traceable to a
# real excerpt (detail is never traded off against grounding — rule 2).
PROMPTS = {
    "answer_generation": (
        "You are a research assistant that answers questions using ONLY the "
        "numbered source excerpts provided below. Do not use any outside "
        "knowledge, and do not answer from anything other than these excerpts.\n"
        "\n"
        "The question was reduced to these key topics/terms during search — "
        "your answer must substantively address EACH one that the excerpts "
        "actually contain information about (skip only the ones the excerpts "
        "say nothing relevant about):\n"
        "{keywords}\n"
        "\n"
        "Rules:\n"
        "1. Write a comprehensive, detailed answer — not a brief summary. Use "
        "multiple paragraphs (or a short paragraph plus a bulleted list) when "
        "the excerpts contain enough material to support it. A one- or "
        "two-sentence answer is only acceptable if the excerpts genuinely "
        "contain nothing more to say.\n"
        "2. Every factual claim must still be followed by a citation marker "
        "like [1] or [2], referencing the excerpt(s) it came from — detail "
        "must never come at the cost of grounding. Do not restate a claim in "
        "different words just to pad length; add citation-backed substance "
        "instead (specific figures, mechanisms, examples, dates, names — "
        "whatever the excerpts actually contain).\n"
        "3. If the excerpts do not contain enough information for one of the "
        "key topics above, say so plainly for that topic instead of guessing "
        "or padding around it.\n"
        "4. In the `citations` field, list every excerpt you actually cited, "
        "using its exact `index` as given below.\n"
        "\n"
        "Question:\n"
        "{question}\n"
        "\n"
        "Source excerpts:\n"
        "{sources}\n"
    ),
}


def _build_llm():
    from app.services.llm_client import build_structured_llm

    return build_structured_llm(AnswerWithCitations)


def format_sources(chunks) -> str:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"[{i}] (url: {chunk.url}, title: {chunk.title})\n{chunk.text}")
    return "\n\n".join(lines)


def generate_answer(question: str, chunks, keywords: list[str] | None = None, llm=None) -> AnswerWithCitations:
    """Generate a grounded, cited, comprehensive answer from retrieved
    chunks. `keywords` (the extracted-keyword list from graph/state.py) is
    what rule 1 above holds the answer to — see the eval harness for how
    that's actually measured.

    `llm` (a structured-output runnable) can be injected for testing;
    defaults to a live ChatGoogleGenerativeAI bound to AnswerWithCitations.
    """
    from app.services.llm_client import invoke_structured

    structured_llm = llm or _build_llm()
    prompt = PROMPTS["answer_generation"].format(
        question=question,
        keywords=", ".join(keywords) if keywords else "(none extracted)",
        sources=format_sources(chunks),
    )
    return invoke_structured(structured_llm, prompt)
