"""Recency enforced in the pipeline, not only asked for in the prompt (found
live 2026-09-25: a backup model presented an Aug 31 figure as "this week").
"""

from datetime import date

import pytest

from app.services import recency
from app.services.embedding_service import ChunkEmbedRetrieveResult, RetrievedChunk
from app.services.search_service import SearchResult

TODAY = date(2026, 9, 25)


def _result(url, published):
    return SearchResult(title=url, url=f"https://{url}.example", content="c", published_date=published)


def _chunk(url, published):
    return RetrievedChunk(text="t", url=f"https://{url}.example", title=url, published_date=published)


# --- reading Tavily's dates ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Wed, 23 Sep 2026 10:00:00 GMT", date(2026, 9, 23)),  # the format seen live
        ("2026-09-21T08:30:00Z", date(2026, 9, 21)),
        ("2026-09-21", date(2026, 9, 21)),
        (None, None),
        ("", None),
        ("sometime last week", None),
    ],
)
def test_published_dates_are_read_from_the_formats_tavily_sends(raw, expected):
    assert recency.parse_published_date(raw) == expected


def test_display_date_is_iso_or_says_unknown():
    assert recency.display_date("Wed, 23 Sep 2026 10:00:00 GMT") == "2026-09-23"
    assert recency.display_date(None) == "date unknown"


# --- (b) which questions are time-bound, and how far back they reach ---


@pytest.mark.parametrize(
    ("query", "days"),
    [
        ("What's happening in global stock markets this week?", 7),
        ("latest Russia war updates", 31),
        ("What are the latest updates on NASA's Artemis program?", 31),
        ("stock market news today", 2),
        ("latest news today", 2),  # several match: the tightest window wins
        ("breaking news on the election", 2),
        ("what is photosynthesis", None),
        ("What caused the 2008 financial crisis?", None),
        ("olive oil health benefits", None),  # whole words only
        ("Where do koalas live?", None),
        ("an outdated map of Europe", None),
        # Not time-bound, on purpose (and in agreement with search_service's
        # own Tavily trigger): live on 2026-09-25 a 31-day window on this one
        # kept 3 of its 10 sources, all undated.
        ("What are the latest advancements in solid-state EV batteries?", None),
        ("recent developments in battery chemistry", None),
        ("What has recently changed in EU privacy law?", None),
    ],
)
def test_time_bound_questions_get_a_window(query, days):
    assert recency.window_days(query) == days


def test_a_this_week_question_drops_older_sources_and_keeps_undated_ones():
    """The live failure: sources dated Sep 21, Sep 17 and Aug 31 plus one
    undated reached the model for a "this week" question on Sep 25."""
    results = [_result("sep21", "Mon, 21 Sep 2026 00:00:00 GMT"), _result("sep17", "Thu, 17 Sep 2026 19:36:08 GMT"),
               _result("aug31", "Mon, 31 Aug 2026 10:54:28 GMT"), _result("undated", None),
               _result("sep18", "Fri, 18 Sep 2026 00:00:00 GMT")]  # exactly 7 days back: inside

    kept = recency.filter_to_window(results, "What's happening in global stock markets this week?", TODAY)

    assert [r.url for r in kept] == ["https://sep21.example", "https://undated.example", "https://sep18.example"]


def test_a_question_that_is_not_time_bound_keeps_every_source():
    results = [_result("old", "Mon, 31 Aug 2020 00:00:00 GMT"), _result("new", "Mon, 21 Sep 2026 00:00:00 GMT")]

    assert recency.filter_to_window(results, "What caused the 2008 financial crisis?", TODAY) == results


# --- (a) newest first, undated last ---


def test_chunks_are_ordered_newest_first_with_undated_last_and_ties_kept_in_relevance_order():
    chunks = [_chunk("undated", None), _chunk("sep17", "Thu, 17 Sep 2026 19:36:08 GMT"),
              _chunk("sep21-a", "Mon, 21 Sep 2026 00:00:00 GMT"), _chunk("aug31", "Mon, 31 Aug 2026 10:54:28 GMT"),
              _chunk("sep21-b", "2026-09-21T09:00:00Z")]

    ordered = recency.newest_first(chunks)

    assert [c.title for c in ordered] == ["sep21-a", "sep21-b", "sep17", "aug31", "undated"]


def test_the_prompt_puts_each_excerpts_date_first():
    from app.services.llm_service import format_sources

    formatted = format_sources(recency.newest_first([_chunk("old", "Mon, 31 Aug 2026 10:54:28 GMT"), _chunk("new", "Wed, 23 Sep 2026 10:00:00 GMT")]))

    assert formatted.index("[1] [2026-09-23] Source: new") < formatted.index("[2] [2026-08-31] Source: old")


# --- wired into the pipeline, before the model sees anything ---


def test_rank_filter_node_drops_out_of_window_sources_but_keeps_all_of_them_as_sources_consulted(mocker):
    from app.graph.nodes import rank_filter_node

    mocker.patch.object(recency, "today_utc", return_value=TODAY)
    results = [_result("sep21", "Mon, 21 Sep 2026 00:00:00 GMT"), _result("aug31", "Mon, 31 Aug 2026 10:54:28 GMT")]

    out = rank_filter_node({"raw_results": results, "keywords": [], "standalone_query": "stock markets this week"})

    assert [r.url for r in out["filtered_results"]] == ["https://sep21.example"]  # what gets embedded and reaches the model
    assert {r.url for r in out["ranked_results"]} == {"https://sep21.example", "https://aug31.example"}  # the user's full list


def test_chunk_embed_retrieve_node_hands_generation_the_chunks_newest_first(mocker):
    from app.graph.nodes import chunk_embed_retrieve_node

    retrieved = [_chunk("aug31", "Mon, 31 Aug 2026 10:54:28 GMT"), _chunk("sep23", "Wed, 23 Sep 2026 10:00:00 GMT")]
    mocker.patch("app.services.embedding_service.embed_and_retrieve", return_value=ChunkEmbedRetrieveResult(chunks=retrieved, retrieved_chunks=retrieved))

    out = chunk_embed_retrieve_node({"standalone_query": "q", "filtered_results": [], "keywords": [], "session_id": "s", "turn_id": "t"})

    assert [c.title for c in out["retrieved_chunks"]] == ["sep23", "aug31"]  # citation [n] now indexes this order


def test_the_pipeline_filter_and_the_tavily_filter_agree_on_every_eval_prompt():
    """Two filters must never disagree about the same question: Tavily's own
    time filter (search_service.is_time_sensitive) and this window."""
    from app.services.search_service import is_time_sensitive
    from eval.run_eval import TEST_PROMPTS

    disagreements = [p for p in TEST_PROMPTS if is_time_sensitive(p) != (recency.window_days(p) is not None)]

    assert disagreements == []
