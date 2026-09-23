"""Prompt construction for the intent classifier (DPR §20.6, Phase 9
Workstream C). Mirrors contextualization_service.py's build_prompt
pattern: a single, reviewable prompt template here, no LLM call in this
module — that happens in app/graph/nodes.py::intent_classify_node via
app/llm_gateway/dispatch.py's Gemini-skipping
generate_structured_router_only().

Only ever rendered on prompt-present attachment turns (DPR §20.2/§20.6);
the prompt-absent flow bypasses the classifier entirely and never reaches
this module.
"""

PROMPTS = {
    "intent_classify": (
        "You are deciding how to best answer a user's question about an "
        "uploaded document. You are given the document's extracted text "
        "content and the user's question. Decide which of four categories "
        "this turn falls into:\n"
        "\n"
        "- doc_only: the question is clearly answerable from the document "
        "content alone. No web search is needed.\n"
        "- web_only: the question is clearly unrelated to the document, or "
        "needs live/current information (news, prices, recent events, "
        "anything that could have changed since the document was written) "
        "that the document cannot contain.\n"
        "- both: the question genuinely needs the document AND a web "
        "search together to be answered well — for example, it asks to "
        "compare the document's content against current information, or "
        "to verify/update something the document claims.\n"
        "- ambiguous: you genuinely cannot confidently decide between the "
        "three options above. This is a real, expected, and honest answer "
        "— use it whenever you are actually unsure. Do NOT default to "
        "'both' or 'web_only' just to avoid admitting uncertainty; a wrong "
        "confident guess is worse than an honest 'ambiguous'.\n"
        "\n"
        "Document content:\n"
        "{extracted_content}\n"
        "\n"
        "User's question:\n"
        "{query}\n"
    ),
}


def build_prompt(query: str, extracted_content: str) -> str:
    """Renders the intent-classification prompt from the user's query and
    the document's extracted content (docling_extract_node's output —
    Docling text or, on the ColPali fallback path, a vision-model
    description; both are treated identically here, per DPR §20.5).
    """
    return PROMPTS["intent_classify"].format(query=query, extracted_content=extracted_content)
