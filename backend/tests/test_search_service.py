import pytest

from app.services import search_service
from app.services.search_service import SearchResult, SearchServiceError, is_time_sensitive, search


class FakeTavilyTool:
    def __init__(self, response):
        self._response = response
        self.calls = []

    def invoke(self, args):
        self.calls.append(args)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class FakeTavilyToolWithRecency:
    """Stands in for TAVILY'S OWN server-side `time_range` filtering (not
    anything this codebase does): the real API excludes stale content
    before this service ever sees a response, so a fake proving that
    behavior is the only honest way to unit-test it.
    """

    def __init__(self, recent_result: dict, stale_result: dict):
        self._recent = recent_result
        self._stale = stale_result
        self.calls = []

    def invoke(self, args):
        self.calls.append(args)
        if args.get("time_range"):
            return {"results": [self._recent]}
        return {"results": [self._recent, self._stale]}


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
    assert tool.calls == [{"query": "query", "include_published_date": True}]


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


# --- Regression coverage for the stale-search-results bug: "latest Russia
# war updates" returned a genuinely year-stale, cited source because
# nothing ever told Tavily to prefer recent content (search() carried no
# time bound at all). ---


def test_a_time_sensitive_query_sends_time_range_month_to_the_real_tavily_call(fake_redis):
    tool = FakeTavilyTool({"results": []})

    search("Give me today's Russia war updates", tool=tool, redis_client=fake_redis)

    assert tool.calls == [{"query": "Give me today's Russia war updates", "include_published_date": True, "time_range": "month"}]


def test_a_non_time_sensitive_query_sends_no_time_range_at_all(fake_redis):
    tool = FakeTavilyTool({"results": []})

    search("what is photosynthesis", tool=tool, redis_client=fake_redis)

    assert tool.calls == [{"query": "what is photosynthesis", "include_published_date": True}]


def test_time_sensitive_query_surfaces_only_the_recent_result(fake_redis):
    """What this proves: the `time_range` parameter reaches the Tavily call,
    which is the thing that excludes stale content server-side, on Tavily's
    own side, before this codebase ever sees the response.
    FakeTavilyToolWithRecency stands in for that real, external filtering
    behavior (its results carry no publish dates; that's covered separately).
    """
    recent = {"title": "Front-line update", "url": "https://recent.example", "content": "This week's front-line update."}
    stale = {"title": "A year-old report", "url": "https://stale.example", "content": "Last year's report on the same front."}
    tool = FakeTavilyToolWithRecency(recent, stale)

    results = search("Give me today's Russia war updates", tool=tool, redis_client=fake_redis)

    assert tool.calls == [{"query": "Give me today's Russia war updates", "include_published_date": True, "time_range": "month"}]
    assert results == [SearchResult(title="Front-line update", url="https://recent.example", content="This week's front-line update.")]


@pytest.mark.parametrize(
    "prompt",
    [
        "What are the latest advancements in solid-state EV batteries?",
        "What is the current state of nuclear fusion energy research?",
        "What caused the 2008 financial crisis?",
    ],
)
def test_existing_eval_baseline_prompts_are_not_newly_flagged_time_sensitive(prompt):
    """These are real prompts from the 14-prompt eval baseline (results.json)
    -- "latest"/"current"/a bare year are exactly the words this fix
    deliberately excluded from the trigger list, because tightening the
    Tavily time window on them would risk excluding perfectly good older
    material and regressing already-recorded scores. Prove the exclusion
    holds, not just assume it.
    """
    assert is_time_sensitive(prompt) is False


def test_the_reported_bug_query_is_flagged_time_sensitive():
    assert is_time_sensitive("latest Russia war updates") is True


# --- the recency filter reaches the REAL Tavily HTTP request ---
# langchain_tavily lets a value set when the tool is BUILT override the one
# passed per call (found 2026-09-24: an invoke-time search_depth was silently
# ignored). These drive the real TavilySearch and its real API wrapper, with
# only the network send replaced, and read the JSON body actually posted.


@pytest.fixture
def posted_bodies(mocker):
    from unittest import mock

    from app.config import Settings

    mocker.patch.object(search_service, "get_settings", return_value=Settings(_env_file=None, TAVILY_API_KEY="test-key"))
    bodies = []

    def fake_post(url, json=None, headers=None, **_kwargs):
        bodies.append(json)
        response = mock.Mock(status_code=200)
        response.json.return_value = {"results": [{"title": "t", "url": "https://t.example", "content": "c"}]}
        return response

    mocker.patch("langchain_tavily._utilities.requests.post", side_effect=fake_post)
    return bodies


def test_the_real_request_body_carries_time_range_month_for_a_time_sensitive_query(posted_bodies, fake_redis):
    search("latest Russia war updates", redis_client=fake_redis)

    assert len(posted_bodies) == 1
    body = posted_bodies[0]
    assert body["query"] == "latest Russia war updates"
    assert body["time_range"] == "month"  # would be missing or different if a build-time value overrode it
    assert body["topic"] == "general"
    assert body["include_published_date"] is True  # topic "general" returns no dates unless asked


def test_the_real_request_body_has_no_time_range_for_a_non_time_sensitive_query(posted_bodies, fake_redis):
    search("what is photosynthesis", redis_client=fake_redis)

    assert "time_range" not in posted_bodies[0]  # a build-time time_range would leak in here


def test_the_built_tool_sets_no_time_range_of_its_own():
    """The override mechanism itself: a time_range set at build time wins over
    every per-call value. It must stay unset so search() decides per query."""
    from app.config import Settings

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(search_service, "get_settings", lambda: Settings(_env_file=None, TAVILY_API_KEY="test-key"))
        tool = search_service._build_search_tool()

    assert tool.time_range is None


# --- publish dates: requested from Tavily, kept on every result ---


def test_every_request_asks_tavily_for_publish_dates(posted_bodies, fake_redis):
    search("what is photosynthesis", redis_client=fake_redis)

    assert posted_bodies[0]["include_published_date"] is True


def test_a_results_publish_date_is_kept_and_a_missing_one_is_none(fake_redis):
    tool = FakeTavilyTool({"results": [
        {"title": "A", "url": "https://a.example", "content": "a", "published_date": "2026-09-21T08:30:00Z"},
        {"title": "B", "url": "https://b.example", "content": "b", "published_date": None},
        {"title": "C", "url": "https://c.example", "content": "c"},
    ]})

    results = search("q", tool=tool, redis_client=fake_redis)

    assert [r.published_date for r in results] == ["2026-09-21T08:30:00Z", None, None]


def test_publish_dates_survive_the_search_cache(fake_redis):
    tool = FakeTavilyTool({"results": [{"title": "A", "url": "https://a.example", "content": "a", "published_date": "2026-09-21"}]})

    search("q", tool=tool, redis_client=fake_redis)
    cached = search("q", tool=tool, redis_client=fake_redis)

    assert len(tool.calls) == 1
    assert cached[0].published_date == "2026-09-21"


def test_results_cached_before_publish_dates_existed_still_load(fake_redis):
    import json

    fake_redis.setex("search:q", 3600, json.dumps([{"title": "A", "url": "https://a.example", "content": "a"}]))

    assert search("q", tool=FakeTavilyTool({"results": []}), redis_client=fake_redis) == [
        SearchResult(title="A", url="https://a.example", content="a", published_date=None)
    ]
