from app.schemas import AnswerWithCitations
from app.services.recency import display_date, today_utc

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
        "Today's date is {today} (UTC). Web excerpts are ordered newest first, "
        "each starting with its publication date as [YYYY-MM-DD] or [date "
        "unknown]; for a question about a specific period, excerpts from "
        "outside that period have already been removed.\n"
        "\n"
        "The question was reduced to these key topics/terms during search — "
        "address EACH one that the excerpts actually contain information about "
        "(skip only the ones the excerpts say nothing relevant about):\n"
        "{keywords}\n"
        "\n"
        "Rules:\n"
        "1. Depth: judge how much detail THIS question and THESE excerpts "
        "actually warrant -- do not default to a short answer, and do not "
        "pad to hit a length target either.\n"
        "   - {depth_target}\n"
        "   - A narrow or simple question with thin excerpts should still "
        "get a short, direct answer -- do not stretch it to reach a length "
        "target. Grounding and real content always come before length.\n"
        "   - If the question itself asks for brevity (e.g. 'give me the "
        "short version', 'just a quick answer', 'shorten this'), give a "
        "short, direct answer regardless of how much the excerpts would "
        "otherwise support.\n"
        "   - 'Detailed' means genuine substance actually stated in the "
        "excerpts -- specifics, context, multiple relevant facts or angles "
        "-- never filler, repetition, or restating a claim in different "
        "words just to add length.\n"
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
        "7. Recency: when excerpts cover the same thing at different times or "
        "disagree, prefer the most recently published ones and say what date "
        "the information is from. If excerpts conflict, say so plainly rather "
        "than silently picking one. If the question is about the present and "
        "the newest excerpt is old compared with today's date, say what date "
        "the latest available source is from. Only state a date that an "
        "excerpt's published date or its text actually gives.\n"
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


# Mirrors app/graph/nodes.py::ATTACHMENT_URL_SCHEME. Not imported from there
# to avoid a circular import (nodes.py imports this module) -- duplicating
# one string constant is cheaper than restructuring imports for it.
_ATTACHMENT_URL_SCHEME = "attachment://"


def format_sources(chunks) -> str:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        # An uploaded document has no publish date to speak of; only web excerpts get one.
        dated = "" if chunk.url.startswith(_ATTACHMENT_URL_SCHEME) else f"[{display_date(chunk.published_date)}] "
        lines.append(f"[{i}] {dated}Source: {chunk.title} (url: {chunk.url})\n{chunk.text}")
    return "\n\n".join(lines)


_WEB_DEPTH_TARGET = (
    "For a typical substantive question backed by real source material, the "
    "normal expectation is roughly two solid paragraphs of genuine depth -- "
    "not one or two thin sentences."
)
_DOCUMENT_DEPTH_TARGET = (
    "This answer is grounded in a single uploaded document, not a synthesis "
    "across multiple web sources -- the normal expectation here is shorter "
    "and more direct: roughly half a paragraph to one paragraph, not the "
    "fuller multi-paragraph bar used for web-search answers."
)


def _depth_target(chunks) -> str:
    """doc_only answers (every retrieved chunk is document-sourced) get the
    shorter bar; web_only, "both" (a genuine mix -- ANY web chunk present
    makes this False), and plain non-attachment turns all get the fuller
    web bar -- "both" naturally leans web per DPR §20.6, since it's
    synthesizing across more material, without a separate branch for it.
    """
    if chunks and all(chunk.url.startswith(_ATTACHMENT_URL_SCHEME) for chunk in chunks):
        return _DOCUMENT_DEPTH_TARGET
    return _WEB_DEPTH_TARGET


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
        depth_target=_depth_target(chunks),
        today=today_utc().isoformat(),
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
