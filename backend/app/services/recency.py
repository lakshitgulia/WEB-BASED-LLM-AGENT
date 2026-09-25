"""Recency handling that does not depend on the answering model obeying a
prompt rule. Found live 2026-09-25: a backup model presented an Aug 31
figure as "this week" even though the prompt told it to prefer the newest
source. So, for a time-bound question, sources outside the asked-for window
are dropped before the model ever sees them, and what remains is ordered
newest first with the date written at the start of each excerpt.
"""

import re
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

# How far back a source may be for a question containing one of these
# phrases (whole words). When several match, the tightest window wins.
# "today" allows 2 days: dates are UTC and Tavily's are estimates.
# "latest"/"recent" are deliberately absent, as in search_service's own
# trigger: "the latest advancements in solid-state EV batteries" is a
# general question, and a 31-day window kept only 3 of its 10 sources
# (all undated) when checked live on 2026-09-25.
_WINDOW_DAYS = (
    (("today", "tonight", "right now", "breaking", "live updates"), 2),
    (("this week",), 7),
    (("this month", "update", "updates", "ongoing"), 31),
)
_PATTERNS = [(re.compile(r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b"), days) for phrases, days in _WINDOW_DAYS]


def today_utc() -> date:
    return datetime.now(timezone.utc).date()


def window_days(query: str) -> int | None:
    """Days back a source may be for this question, or None if it isn't time-bound."""
    lowered = query.lower()
    matched = [days for pattern, days in _PATTERNS if pattern.search(lowered)]
    return min(matched) if matched else None


def parse_published_date(raw: str | None) -> date | None:
    """Tavily's published_date as a date. Seen live as RFC 2822
    ("Wed, 23 Sep 2026 10:00:00 GMT"); ISO 8601 accepted too. None when
    missing or unreadable -- an unreadable date is treated as undated."""
    if not raw:
        return None
    try:
        return parsedate_to_datetime(raw).date()
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def display_date(raw: str | None) -> str:
    parsed = parse_published_date(raw)
    return parsed.isoformat() if parsed else "date unknown"


def filter_to_window(results: list, query: str, today: date) -> list:
    """Drop results dated before the question's window. Undated results are
    kept (there's no evidence they're stale); non-time-bound questions are
    untouched."""
    days = window_days(query)
    if days is None:
        return results
    oldest = today - timedelta(days=days)
    return [r for r in results if (published := parse_published_date(r.published_date)) is None or published >= oldest]


def newest_first(chunks: list) -> list:
    """Dated chunks newest first, undated ones last. Stable, so chunks with the
    same date keep their retrieval (relevance) order."""

    def key(chunk):
        published = parse_published_date(chunk.published_date)
        return (1, 0) if published is None else (0, -published.toordinal())

    return sorted(chunks, key=key)
