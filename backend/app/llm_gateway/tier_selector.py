"""Tier selection for the Phase 8 LLM gateway (DPR §6): decides which
litellm `Router` `model_name` tier ("smart" or "fast") a prompt should
start at. Router's own fallback cascade (layer 1: smart -> fast ->
fallback) still takes over from there if the starting tier is exhausted —
this module only picks where a prompt starts, never a hard requirement.

Two custom layers, checked in this order (DPR §6):
  - layer 3 (KEYWORD_TIER_MAP): comparison/analysis/citation language ->
    "smart"; simple lookups -> "fast". Checked first, since it's the
    cheapest and most decisive signal when it fires.
  - layer 2 (score_complexity): prompt length, question count, connective
    words -> prefers "smart" for harder prompts. Used only when no keyword
    matched.
"""

# Phrases that signal a question needs careful reasoning, comparison, or a
# well-grounded citation. A SHORT prompt can still need "smart" ("Python vs
# Rust?"), which is why this is checked before the length-based heuristic.
_SMART_PHRASES = (
    "compare", "comparison", "difference", "differences", "versus", " vs ", "vs.",
    "analyze", "analysis", "evaluate", "evaluation", "pros and cons",
    "advantages and disadvantages", "cite", "citation", "citations",
    "source", "sources", "why", "trade-off", "tradeoff", "trade off",
)
# Simple-lookup phrasing. A LONG prompt can still be simple ("List the five
# longest rivers in South America, in order of length."), so this is also
# checked before the length heuristic, not folded into it.
_FAST_PHRASES = (
    "what is", "what's", "who is", "who's", "when is", "when did", "where is",
    "define", "definition of", "how many", "how much", "what time",
)

# Connective/contrastive words are a cheap proxy for multi-part reasoning
# ("X, but Y, so Z" is harder to answer well than a single plain fact).
_CONNECTIVES = ("but", "however", "although", "therefore", "because", "while", "whereas")
_LONG_PROMPT_CHARS = 220  # roughly two-plus sentences of real question
_MANY_QUESTIONS = 2  # more than one "?" suggests a multi-part ask


def score_complexity(prompt: str) -> bool:
    """True if `prompt` looks complex enough to prefer the "smart" tier —
    long, multi-question, or full of connective/contrastive language.
    False (prefer "fast") for a short, single, plain question.
    """
    text = prompt.strip()
    if not text:
        return False
    question_count = text.count("?")
    has_connective = any(word in text.lower() for word in _CONNECTIVES)
    return len(text) > _LONG_PROMPT_CHARS or question_count > _MANY_QUESTIONS or has_connective


def select_tier(prompt: str) -> str:
    """The tier ("smart" or "fast") this prompt should start the Router's
    fallback cascade at.
    """
    lowered = prompt.lower()
    for phrase in _SMART_PHRASES:
        if phrase in lowered:
            return "smart"
    for phrase in _FAST_PHRASES:
        if phrase in lowered:
            return "fast"
    return "smart" if score_complexity(prompt) else "fast"
