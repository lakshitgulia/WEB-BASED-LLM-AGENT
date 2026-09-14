from app.schemas import AnswerWithCitations

# Single, reviewable location for every prompt template this service uses.
PROMPTS = {
    "answer_generation": (
        "You are a research assistant that answers questions using ONLY the "
        "numbered source excerpts provided below. Do not use any outside "
        "knowledge, and do not answer from anything other than these excerpts.\n"
        "\n"
        "Rules:\n"
        "1. Every factual claim in your answer must be followed by a citation "
        "marker like [1] or [2], referencing the excerpt(s) it came from.\n"
        "2. If the excerpts do not contain enough information to answer the "
        "question, say so plainly instead of guessing.\n"
        "3. In the `citations` field, list every excerpt you actually cited, "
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


def generate_answer(question: str, chunks, llm=None) -> AnswerWithCitations:
    """Generate a grounded, cited answer from retrieved chunks.

    `llm` (a structured-output runnable) can be injected for testing;
    defaults to a live ChatGoogleGenerativeAI bound to AnswerWithCitations.
    """
    from app.services.llm_client import invoke_structured

    structured_llm = llm or _build_llm()
    prompt = PROMPTS["answer_generation"].format(question=question, sources=format_sources(chunks))
    return invoke_structured(structured_llm, prompt)
