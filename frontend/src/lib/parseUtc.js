// Matches a trailing "Z" or a numeric offset like "+05:30"/"-0500" -- not the
// dashes inside the date part ("2026-09-25"), which this only checks the end for.
const HAS_TIMEZONE = /(?:Z|[+-]\d{2}:?\d{2})$/;

/** Parses a backend timestamp string as UTC when it carries no timezone marker
 * of its own. The backend's own datetimes are timezone-aware UTC (chat_log.py),
 * but SQLite has no timezone-aware column type, so SQLAlchemy strips that info
 * on the round trip -- what actually reaches the browser is a naive ISO string
 * like "2026-09-25T06:50:36.909248". `new Date(...)` treats a string with no
 * offset as LOCAL time, not UTC, so every such timestamp read this way is off
 * by the viewer's own UTC offset -- confirmed live: a session created seconds
 * ago showed "5h ago" immediately, in IST (UTC+5:30). Route every backend
 * timestamp through this one function rather than `new Date()` directly. */
export function parseUtc(isoString) {
  return new Date(HAS_TIMEZONE.test(isoString) ? isoString : `${isoString}Z`);
}
