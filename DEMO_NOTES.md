# Demo notes

*Started 2026-09-25. This file is a work in progress — the full demo-readiness pass (setup check, sample questions, complete known-limitations list) is a separate, not-yet-started task.*

## Known limitations

- **Session/message timestamps assume the backend sends UTC-explicit datetimes, but it doesn't yet.** `chat_log.py` creates timezone-aware UTC datetimes, but SQLite drops that timezone info when the value round-trips through the database, so the API serializes a naive ISO string (e.g. `"2026-09-25T06:50:36.909248"`, no `Z`/offset). Fixed on the frontend today (`frontend/src/lib/parseUtc.js` treats a marker-less timestamp as UTC), so displayed relative times are now correct. The backend itself still needs a fix — serialize datetimes with an explicit UTC offset — so this doesn't stay a frontend-only workaround.
