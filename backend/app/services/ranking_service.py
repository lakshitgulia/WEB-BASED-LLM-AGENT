from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.services.search_service import SearchResult
from app.services.text_utils import tokenize


@dataclass(frozen=True)
class RankedResult:
    result: SearchResult
    score: float


def rank_and_filter(
    results: list[SearchResult],
    keywords: list[str],
    threshold_ratio: float | None = None,
) -> list[SearchResult]:
    """Score results against keywords with BM25 and drop low-relevance ones.

    A result survives only if its score is at least `threshold_ratio` of the
    batch's top score (default from Settings.RANKING_RELEVANCE_THRESHOLD_RATIO).
    Relative rather than absolute, since raw BM25 magnitude depends on corpus
    size/idf and isn't comparable across queries.
    """
    if not results or not keywords:
        return list(results)

    ratio = (
        threshold_ratio
        if threshold_ratio is not None
        else get_settings().RANKING_RELEVANCE_THRESHOLD_RATIO
    )

    corpus = [tokenize(r.content) for r in results]
    bm25 = BM25Okapi(corpus)
    query_tokens = tokenize(" ".join(keywords))
    scores = bm25.get_scores(query_tokens)

    max_score = max(scores) if len(scores) else 0.0
    if max_score <= 0:
        # No keyword overlap at all in the batch — no signal to filter on.
        return list(results)

    threshold = max_score * ratio
    ranked = sorted(
        (RankedResult(result=r, score=s) for r, s in zip(results, scores)),
        key=lambda ranked_result: ranked_result.score,
        reverse=True,
    )
    return [rr.result for rr in ranked if rr.score >= threshold]
