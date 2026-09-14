import yake

MAX_NGRAM_SIZE = 2
DEDUPLICATION_THRESHOLD = 0.9
TOP_N_KEYWORDS = 8


def extract(text: str) -> list[str]:
    """Extract ranked keyword/keyphrase candidates from text using YAKE."""
    if not text or not text.strip():
        return []

    extractor = yake.KeywordExtractor(
        lan="en",
        n=MAX_NGRAM_SIZE,
        dedup_lim=DEDUPLICATION_THRESHOLD,
        top=TOP_N_KEYWORDS,
    )
    # YAKE scores are "lower is better" — sort ascending to rank best first.
    keywords = extractor.extract_keywords(text)
    keywords.sort(key=lambda pair: pair[1])
    return [keyword for keyword, _score in keywords]
