from dataclasses import asdict, dataclass

from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.core import cache

MAX_RESULTS = 10
SEARCH_DEPTH = "advanced"
INCLUDE_RAW_CONTENT = "markdown"


class SearchServiceError(Exception):
    """Raised when the web search call fails, or Tavily reports an error payload."""


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    content: str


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
def _invoke(tool, query: str) -> dict:
    return tool.invoke({"query": query})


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
    raw = _invoke(tool, query)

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
        )
        for item in items
    ]

    cache.set_cached_search_results(query, [asdict(result) for result in results], redis_client=redis_client)
    return results
