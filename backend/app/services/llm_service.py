from app.schemas import AnswerWithCitations

# Single, reviewable location for every prompt template this service uses.
#
# Written to meet DPR's answer-quality bar (keyword/topic coverage + citation
# validity, both >=85% — scored by backend/eval/run_eval.py). The grounding
# rules (2-4) come from reading the judged failures of the first eval run
# (2026-09-19, 78.6% citation validity): the unsupported sentences were never
# invented facts but glue — an inferred cause or purpose ("because…", "to
# capture…"), a role the excerpt never states, a comparison it never makes, or
# one sentence merging two excerpts into a relationship neither states.
PROMPTS = {
    "answer_generation": (
        "You are a research assistant that answers questions using ONLY the "
        "numbered source excerpts provided below. Do not use any outside "
        "knowledge, and do not answer from anything other than these excerpts.\n"
        "\n"
        "The question was reduced to these key topics/terms during search — "
        "address EACH one that the excerpts actually contain information about "
        "(skip only the ones the excerpts say nothing relevant about):\n"
        "{keywords}\n"
        "\n"
        "Rules:\n"
        "1. Write a comprehensive, detailed answer — not a brief summary — "
        "but only as long as the excerpts support. Grounding always beats "
        "length: if the excerpts are thin, a shorter answer is the correct "
        "answer. Never pad, and never restate a claim in different words.\n"
        "2. Every sentence must be something a cited excerpt EXPLICITLY states. "
        "Use the excerpt's own facts, figures, names, dates and mechanisms. "
        "Do not add explanations, definitions, reasons or context from your "
        "own knowledge, even when you are certain they are true and even "
        "when they would make the answer read more smoothly.\n"
        "3. Do not infer. Do not connect two facts with a cause, purpose or "
        "comparison ('because', 'therefore', 'so that', 'which means', 'in "
        "order to', 'compared to', 'unlike') unless a cited excerpt states "
        "that exact relationship. Do not say what something is FOR, what "
        "role it plays, or why it exists unless an excerpt says so. If two "
        "excerpts each state one fact, write two separate sentences — do not "
        "join them into a third claim neither excerpt makes.\n"
        "4. Put a citation marker like [1] or [2] at the end of EVERY "
        "sentence, naming only the excerpt(s) that state that sentence. Write "
        "every sentence (and every bullet) as a complete, self-contained "
        "statement with its own marker. If an excerpt is cut off mid-sentence, "
        "do not complete it.\n"
        "5. If the excerpts do not contain enough information for one of the "
        "key topics above, say so plainly for that topic instead of guessing "
        "or padding around it.\n"
        "6. In the `citations` field, list every excerpt you actually cited, "
        "using its exact `index` as given below.\n"
        "\n"
        "Before finishing, check each sentence: can you point to the words in "
        "a cited excerpt that state it? If not, delete it or rewrite it to "
        "say only what the excerpt does state.\n"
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


def build_prompt(question: str, chunks, keywords: list[str] | None = None) -> str:
    """The rendered answer_generation prompt — the single source of this
    prompt's construction, shared by generate_answer (Gemini-only) and
    app/llm_gateway/dispatch.py's gateway path (Phase 8), so both send the
    model the exact same instructions.
    """
    return PROMPTS["answer_generation"].format(
        question=question,
        keywords=", ".join(keywords) if keywords else "(none extracted)",
        sources=format_sources(chunks),
    )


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
    return invoke_structured(structured_llm, build_prompt(question, chunks, keywords))
