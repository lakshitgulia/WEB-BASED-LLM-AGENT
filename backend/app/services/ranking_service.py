from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.services.search_service import SearchResult
from app.services.text_utils import tokenize


@dataclass(frozen=True)
class RankedResult:
    result: SearchResult
    score: float


def rank(results: list[SearchResult], keywords: list[str]) -> list[RankedResult]:
    """Score every result against the keywords with BM25 and return ALL of
    them in ranked (descending score) order — nothing dropped.

    This is the full top-10 list the frontend shows as "sources consulted"
    (DPR §9), independent of which subset survives `filter_ranked`'s
    embedding-stage cutoff. Ties (including the all-zero-score case, when
    there's no keyword overlap at all) keep the original result order via a
    stable sort.
    """
    if not results:
        return []
    if not keywords:
        return [RankedResult(result=r, score=0.0) for r in results]

    corpus = [tokenize(r.content) for r in results]
    bm25 = BM25Okapi(corpus)
    query_tokens = tokenize(" ".join(keywords))
    scores = bm25.get_scores(query_tokens)

    # sorted() is stable, so equal scores preserve the input (Tavily
    # relevance) order rather than shuffling on ties.
    return sorted(
        (RankedResult(result=r, score=s) for r, s in zip(results, scores)),
        key=lambda ranked_result: ranked_result.score,
        reverse=True,
    )


def filter_ranked(ranked: list[RankedResult], threshold_ratio: float | None = None) -> list[SearchResult]:
    """Drop low-relevance results from an already-ranked list, before the
    (costlier) embedding step.

    A result survives only if its score is at least `threshold_ratio` of the
    batch's top score (default from Settings.RANKING_RELEVANCE_THRESHOLD_RATIO).
    Relative rather than absolute, since raw BM25 magnitude depends on corpus
    size/idf and isn't comparable across queries. Returns everything when
    there's no keyword signal to filter on at all (no keywords, or zero
    overlap in the whole batch — both yield an all-zero top score).

    Takes the output of `rank()` instead of re-scoring raw results, so the
    graph scores each batch with BM25 exactly once and derives both the
    full "sources consulted" list and this filtered subset from that one pass.
    """
    if not ranked or ranked[0].score <= 0:
        return [rr.result for rr in ranked]

    ratio = (
        threshold_ratio
        if threshold_ratio is not None
        else get_settings().RANKING_RELEVANCE_THRESHOLD_RATIO
    )
    threshold = ranked[0].score * ratio
    return [rr.result for rr in ranked if rr.score >= threshold]
