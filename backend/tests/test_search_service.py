import pytest

from app.services import search_service
from app.services.search_service import SearchResult, SearchServiceError, search


class FakeTavilyTool:
    def __init__(self, response):
        self._response = response
        self.calls = []

    def invoke(self, args):
        self.calls.append(args)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def test_search_normalizes_results_preferring_raw_content(fake_redis):
    tool = FakeTavilyTool(
        {
            "results": [
                {"title": "A", "url": "https://a.example", "content": "short a", "raw_content": "full a"},
                {"title": "B", "url": "https://b.example", "content": "short b"},
            ]
        }
    )

    results = search("query", tool=tool, redis_client=fake_redis)

    assert results == [
        SearchResult(title="A", url="https://a.example", content="full a"),
        SearchResult(title="B", url="https://b.example", content="short b"),
    ]
    assert tool.calls == [{"query": "query"}]


def test_search_raises_on_error_payload(fake_redis):
    tool = FakeTavilyTool({"error": "rate limited"})

    with pytest.raises(SearchServiceError, match="rate limited"):
        search("query", tool=tool, redis_client=fake_redis)


def test_search_retries_then_succeeds_on_transient_failure(mocker, fake_redis):
    tool = mocker.Mock()
    tool.invoke.side_effect = [ConnectionError("boom"), ConnectionError("boom"), {"results": []}]

    # Speed up the test: skip tenacity's real exponential wait.
    mocker.patch.object(search_service._invoke.retry, "wait", return_value=0)

    results = search("query", tool=tool, redis_client=fake_redis)

    assert results == []
    assert tool.invoke.call_count == 3


def test_search_gives_up_after_max_attempts(mocker, fake_redis):
    tool = mocker.Mock()
    tool.invoke.side_effect = ConnectionError("boom")
    mocker.patch.object(search_service._invoke.retry, "wait", return_value=0)

    with pytest.raises(ConnectionError):
        search("query", tool=tool, redis_client=fake_redis)

    assert tool.invoke.call_count == 3


def test_search_uses_the_cache_on_a_repeated_query_instead_of_calling_tavily_again(fake_redis):
    tool = FakeTavilyTool({"results": [{"title": "A", "url": "https://a.example", "content": "full a"}]})

    first = search("What are the main applications of quantum computing?", tool=tool, redis_client=fake_redis)
    second = search("What are the main applications of quantum computing?", tool=tool, redis_client=fake_redis)

    assert first == second == [SearchResult(title="A", url="https://a.example", content="full a")]
    assert len(tool.calls) == 1, "second identical query should have hit the cache, not called Tavily again"


def test_search_cache_is_case_and_whitespace_insensitive(fake_redis):
    tool = FakeTavilyTool({"results": [{"title": "A", "url": "https://a.example", "content": "full a"}]})

    search("Quantum Computing", tool=tool, redis_client=fake_redis)
    search("  quantum computing  ", tool=tool, redis_client=fake_redis)

    assert len(tool.calls) == 1


def test_search_cache_is_keyed_per_query_not_shared_across_different_queries(fake_redis):
    tool = FakeTavilyTool({"results": [{"title": "A", "url": "https://a.example", "content": "full a"}]})

    search("quantum computing", tool=tool, redis_client=fake_redis)
    search("classical computing", tool=tool, redis_client=fake_redis)

    assert len(tool.calls) == 2
