from dataclasses import asdict, dataclass

from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.core import cache

MAX_RESULTS = 10
SEARCH_DEPTH = "advanced"
INCLUDE_RAW_CONTENT = "markdown"

# Phrases that signal a query wants the current, ongoing state of a
# fast-moving story, not just general information about a topic. A real bug
# found live: "latest Russia war updates" returned a genuinely year-stale
# source, because nothing ever told Tavily to prefer recent content -- the
# call carried no time bound at all. Deliberately excludes "latest" and
# "current"/"currently", and any bare date-pattern matching: both fire on
# non-time-sensitive prompts already in the eval baseline ("latest
# advancements in solid-state EV batteries", "current state of nuclear
# fusion energy research", "What caused the 2008 financial crisis?"), where
# a tight recency window would exclude perfectly good older material
# instead of fixing anything.
_TIME_SENSITIVE_PHRASES = (
    "today", "this week", "this month", "right now", "breaking",
    "ongoing", "update", "updates", "live",
)
# Tavily's own field docs recommend a wider window for less-popular/niche
# topics; "month" still excludes a year-stale article while giving a
# slower-moving story room to have real, useful sources.
RECENCY_TIME_RANGE = "month"


def is_time_sensitive(query: str) -> bool:
    """True if `query` reads like it wants an ongoing story's current state
    rather than general information about its topic (see `search()`)."""
    lowered = query.lower()
    return any(phrase in lowered for phrase in _TIME_SENSITIVE_PHRASES)


class SearchServiceError(Exception):
    """Raised when the web search call fails, or Tavily reports an error payload."""


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    content: str
    # Tavily's best estimate of when the page was published or last updated;
    # None when it detected no date (or for results cached before this field).
    published_date: str | None = None


def _build_search_tool():
    from langchain_tavily import TavilySearch

    settings = get_settings()
    return TavilySearch(
        max_results=MAX_RESULTS,
        search_depth=SEARCH_DEPTH,
        include_raw_content=INCLUDE_RAW_CONTENT,
        tavily_api_key=settings.TAVILY_API_KEY,
    )


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
)
def _invoke(tool, invoke_args: dict) -> dict:
    return tool.invoke(invoke_args)


def search(query: str, tool=None, redis_client=None) -> list[SearchResult]:
    """Run a Tavily web search and return normalized results, checking the
    shared Redis cache first (DPR §8) — keyed by the exact query text (the
    standalone query, not its extracted keywords, since that's the literal
    string Tavily is asked with). Shared across sessions/users on purpose:
    the same search query returns the same Tavily data regardless of who's
    asking, so there's no per-session scoping here.

    `tool`/`redis_client` can be injected for testing; default to a live
    TavilySearch tool and the real Redis client.
    """
    cached = cache.get_cached_search_results(query, redis_client=redis_client)
    if cached is not None:
        return [SearchResult(**item) for item in cached]

    tool = tool or _build_search_tool()
    # Per call, not at tool construction: langchain_tavily silently drops
    # include_published_date when set at build time (verified 2026-09-25),
    # and for topic "general" Tavily only returns dates when asked.
    invoke_args = {"query": query, "include_published_date": True}
    if is_time_sensitive(query):
        invoke_args["time_range"] = RECENCY_TIME_RANGE
    raw = _invoke(tool, invoke_args)

    if isinstance(raw, dict) and "error" in raw:
        raise SearchServiceError(str(raw["error"]))

    items = raw.get("results", []) if isinstance(raw, dict) else []
    results = [
        SearchResult(
            title=item.get("title", ""),
            url=item.get("url", ""),
            # Prefer the full article text (raw_content) when available;
            # fall back to the short snippet Tavily always returns.
            content=item.get("raw_content") or item.get("content", ""),
            published_date=item.get("published_date"),
        )
        for item in items
    ]

    cache.set_cached_search_results(query, [asdict(result) for result in results], redis_client=redis_client)
    return results
