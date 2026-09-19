import atexit
from contextlib import ExitStack
from functools import lru_cache

from langgraph.checkpoint.base import BaseCheckpointSaver

from app.config import get_settings

_exit_stack = ExitStack()
atexit.register(_exit_stack.close)

# Every non-builtin type that ever ends up in GraphState (and therefore
# gets checkpointed) must be listed here. Without this, the checkpointer's
# msgpack serializer treats them as "unregistered" — permissive by default
# (allowed with a warning) but this is actually a security allowlist: per
# langgraph-checkpoint's own docs, an attacker who can write to the
# checkpoint store could otherwise trigger deserialization of arbitrary
# types. Listing exactly the types we use, instead of leaving the
# permissive default, closes that off.
_ALLOWED_MSGPACK_MODULES = [
    ("app.services.search_service", "SearchResult"),
    ("app.services.embedding_service", "RetrievedChunk"),
    ("app.schemas", "Citation"),
]


def _build_serde():
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)


@lru_cache
def get_checkpointer() -> BaseCheckpointSaver:
    """Short-term (thread/session) memory backend for the graph, selected via
    Settings.CHECKPOINTER_BACKEND (DPR §4.1):

    - "memory": InMemorySaver — dev default, resets on restart.
    - "sqlite": SqliteSaver — the DPR's chosen durable backend
      (langgraph-checkpoint-sqlite, already in requirements.txt).
      KNOWN DEFECT (found in the Phase 7 reconciliation): SqliteSaver is a
      SYNC saver, but every chat route drives the graph with the async
      `ainvoke`/`astream`, so with this backend /chat, /chat/batch and
      /chat/stream all fail with "The SqliteSaver does not support async
      methods". Only "memory" works end to end today; AsyncSqliteSaver
      (aiosqlite is already a transitive dependency) is the intended fix.
    - "postgres": documented stub only, not wired — an accepted deviation
      (DPR: SQLite is the durable backend), not a gap.
    """
    settings = get_settings()
    backend = settings.CHECKPOINTER_BACKEND

    if backend == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver(serde=_build_serde())

    if backend == "sqlite":
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        # SqliteSaver.from_conn_string() doesn't accept a custom serde, so
        # the connection is opened directly here and kept open for the
        # process's lifetime (this saver must persist across every request).
        conn = sqlite3.connect(settings.CHECKPOINTER_SQLITE_PATH, check_same_thread=False)
        _exit_stack.callback(conn.close)
        return SqliteSaver(conn, serde=_build_serde())

    if backend == "postgres":
        raise NotImplementedError(
            "CHECKPOINTER_BACKEND='postgres' is not wired — it is a "
            "documented stub. Set 'memory' or 'sqlite'."
        )

    raise ValueError(f"Unknown CHECKPOINTER_BACKEND: {backend!r}")
