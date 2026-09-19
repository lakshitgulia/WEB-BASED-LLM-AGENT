from app.services.ranking_service import filter_ranked, rank
from app.services.search_service import SearchResult

KEYWORDS = ["quantum computing", "applications"]


def rank_and_filter(results, keywords, threshold_ratio=None):
    """rank() -> filter_ranked(), the exact two-step composition the graph's
    rank_filter_node performs (nodes.py) — spelled out once here so each
    test below reads as one behavior, not two calls.
    """
    return filter_ranked(rank(results, keywords), threshold_ratio)


RELEVANT = SearchResult(
    title="Quantum Computing Applications in Cryptography",
    url="https://example.com/quantum-crypto",
    content=(
        "Quantum computing applications in cryptography allow breaking classical "
        "encryption schemes using quantum algorithms like Shor's algorithm."
    ),
)

IRRELEVANT_PASTA = SearchResult(
    title="Best Pasta Recipes for Weeknight Dinners",
    url="https://example.com/pasta",
    content="These pasta recipes are quick, easy, and perfect for a weeknight dinner.",
)

IRRELEVANT_FASHION = SearchResult(
    title="Top Celebrity Fashion Trends",
    url="https://example.com/fashion",
    content="Celebrity fashion trends this season include oversized blazers and vintage denim.",
)


def test_relevant_result_survives_and_irrelevant_ones_are_dropped():
    survivors = rank_and_filter([RELEVANT, IRRELEVANT_PASTA, IRRELEVANT_FASHION], KEYWORDS)

    assert survivors == [RELEVANT]


def test_empty_keywords_returns_all_results_unfiltered():
    results = [RELEVANT, IRRELEVANT_PASTA]
    assert rank_and_filter(results, []) == results


def test_empty_results_returns_empty_list():
    assert rank_and_filter([], KEYWORDS) == []


def test_no_keyword_overlap_at_all_keeps_everything():
    # If nothing in the batch matches the keywords, there's no signal to
    # filter on — don't silently drop everything.
    survivors = rank_and_filter([IRRELEVANT_PASTA, IRRELEVANT_FASHION], KEYWORDS)
    assert survivors == [IRRELEVANT_PASTA, IRRELEVANT_FASHION]


def test_stricter_threshold_ratio_can_drop_more():
    strongly_relevant = SearchResult(
        title="Quantum Computing Overview",
        url="https://example.com/quantum-overview",
        content=(
            "Quantum computing applications span cryptography and chemistry "
            "simulation, making quantum computing a transformative technology "
            "with many real world applications today."
        ),
    )
    weakly_related = SearchResult(
        title="Computing Infrastructure Upgrade",
        url="https://example.com/computing-infra",
        content="Computing infrastructure at the company was upgraded last year to support faster data processing.",
    )
    filler = [
        SearchResult(title="Bakeries", url="https://example.com/bakeries", content="Bakeries in Paris are famous for croissants and fresh baguettes."),
        SearchResult(title="Marathon", url="https://example.com/marathon", content="The local marathon route passes through five different neighborhoods."),
        SearchResult(title="Museum", url="https://example.com/museum", content="A new art museum opened downtown featuring sculptures from local artists."),
        SearchResult(title="Parks", url="https://example.com/parks", content="The city council approved funding for three new public parks this summer."),
    ]
    batch = [strongly_relevant, weakly_related, *filler]

    lenient = rank_and_filter(batch, KEYWORDS, threshold_ratio=0.05)
    strict = rank_and_filter(batch, KEYWORDS, threshold_ratio=0.5)

    assert weakly_related in lenient
    assert weakly_related not in strict
    assert strongly_relevant in strict


def test_rank_returns_every_result_none_dropped():
    batch = [IRRELEVANT_PASTA, RELEVANT, IRRELEVANT_FASHION]
    ranked = rank(batch, KEYWORDS)

    assert {rr.result for rr in ranked} == set(batch)
    assert ranked[0].result == RELEVANT  # highest-scoring first


def test_rank_is_descending_by_score():
    ranked = rank([RELEVANT, IRRELEVANT_PASTA, IRRELEVANT_FASHION], KEYWORDS)
    scores = [rr.score for rr in ranked]
    assert scores == sorted(scores, reverse=True)


def test_rank_with_no_keywords_gives_every_result_zero_score_in_input_order():
    batch = [IRRELEVANT_PASTA, RELEVANT]
    ranked = rank(batch, [])
    assert [rr.result for rr in ranked] == batch
    assert all(rr.score == 0.0 for rr in ranked)


def test_filter_ranked_never_returns_more_than_rank_did():
    batch = [RELEVANT, IRRELEVANT_PASTA, IRRELEVANT_FASHION]
    ranked_urls = {rr.result.url for rr in rank(batch, KEYWORDS)}
    filtered_urls = {r.url for r in rank_and_filter(batch, KEYWORDS)}
    assert filtered_urls <= ranked_urls
