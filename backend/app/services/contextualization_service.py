from langchain_core.messages import BaseMessage, trim_messages

from app.config import get_settings
from app.schemas import StandaloneQuery

# Single, reviewable location for every prompt template this service uses.
PROMPTS = {
    "contextualize": (
        "Given the conversation history below and a new user question, decide "
        "whether the question can be understood on its own.\n"
        "\n"
        "- If the question is already self-contained, return it EXACTLY as given.\n"
        "- If it depends on the conversation (e.g. it uses pronouns like "
        '"it", "that", "those", or otherwise implicitly refers to something '
        "discussed earlier), rewrite it into a standalone question that "
        "makes sense without the history. Rewrite the question only — do "
        "not answer it.\n"
        "\n"
        "Conversation history:\n"
        "{history}\n"
        "\n"
        "New question:\n"
        "{question}\n"
    ),
}


def _build_llm():
    from app.services.llm_client import build_structured_llm

    return build_structured_llm(StandaloneQuery)


def trim_chat_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Cap history by BOTH the last N turns and a token budget (DPR §4.4),
    whichever is tighter.
    """
    settings = get_settings()
    recent = messages[-(settings.CHAT_HISTORY_MAX_TURNS * 2):]
    if not recent:
        return recent
    return trim_messages(
        recent,
        max_tokens=settings.CHAT_HISTORY_MAX_TOKENS,
        token_counter="approximate",
        strategy="last",
    )


def format_history(messages: list[BaseMessage]) -> str:
    if not messages:
        return "(no prior turns)"
    lines = []
    for message in messages:
        role = "User" if message.type == "human" else "Assistant"
        lines.append(f"{role}: {message.content}")
    return "\n".join(lines)


def build_prompt(prompt: str, chat_history: list[BaseMessage]) -> str:
    """The rendered contextualize prompt — the single source of this
    prompt's construction, shared by contextualize (Gemini-only) and
    app/llm_gateway/dispatch.py's gateway path (Phase 8). Callers with no
    chat_history should skip the LLM call entirely (see contextualize
    below) rather than call this — there is nothing to contextualize
    against on a session's first turn.
    """
    trimmed = trim_chat_history(chat_history)
    return PROMPTS["contextualize"].format(history=format_history(trimmed), question=prompt)


def contextualize(prompt: str, chat_history: list[BaseMessage], llm=None) -> str:
    """Rewrite `prompt` into a standalone question using recent chat history,
    or return it unchanged if it's already self-contained.

    Skips the LLM call entirely when there's no history yet (first turn of
    a session) — nothing to contextualize against, so the raw prompt already
    is the standalone query.
    """
    if not chat_history:
        return prompt

    from app.services.llm_client import invoke_structured

    structured_llm = llm or _build_llm()
    rendered_prompt = build_prompt(prompt, chat_history)
    result = invoke_structured(structured_llm, rendered_prompt)
    return result.standalone_query
