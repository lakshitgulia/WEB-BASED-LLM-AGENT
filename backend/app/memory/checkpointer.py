import asyncio

from langgraph.checkpoint.base import BaseCheckpointSaver

from app.config import get_settings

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


# One process-wide saver, created lazily on first use. It has to be created
# INSIDE the running event loop (AsyncSqliteSaver captures
# asyncio.get_running_loop() and owns an aiosqlite connection), which is why
# this is an async accessor rather than an import-time/lru_cache constant.
_checkpointer: BaseCheckpointSaver | None = None
_sqlite_conn = None
_init_lock = asyncio.Lock()


async def _build_checkpointer() -> BaseCheckpointSaver:
    global _sqlite_conn
    settings = get_settings()
    backend = settings.CHECKPOINTER_BACKEND

    if backend == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver(serde=_build_serde())

    if backend == "sqlite":
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        # AsyncSqliteSaver.from_conn_string() doesn't accept a custom serde,
        # so the connection is opened directly and kept open for the
        # process's lifetime (closed by close_checkpointer()).
        _sqlite_conn = await aiosqlite.connect(settings.CHECKPOINTER_SQLITE_PATH)
        return AsyncSqliteSaver(_sqlite_conn, serde=_build_serde())

    if backend == "postgres":
        raise NotImplementedError(
            "CHECKPOINTER_BACKEND='postgres' is not wired — it is a "
            "documented stub. Set 'memory' or 'sqlite'."
        )

    raise ValueError(f"Unknown CHECKPOINTER_BACKEND: {backend!r}")


async def get_checkpointer() -> BaseCheckpointSaver:
    """Short-term (thread/session) memory backend for the graph, selected via
    Settings.CHECKPOINTER_BACKEND (DPR §4.1):

    - "memory": InMemorySaver — dev default, resets on restart.
    - "sqlite": AsyncSqliteSaver — the DPR's chosen durable backend
      (langgraph-checkpoint-sqlite / aiosqlite). It must be the ASYNC saver:
      every chat route drives the graph with `ainvoke`/`astream`, and the
      sync SqliteSaver this used to return fails every one of them with
      "The SqliteSaver does not support async methods"
      (tests/test_checkpointer_sqlite.py is the regression guard).
    - "postgres": documented stub only, not wired — an accepted deviation
      (DPR: SQLite is the durable backend), not a gap.
    """
    global _checkpointer
    if _checkpointer is None:
        async with _init_lock:
            if _checkpointer is None:
                _checkpointer = await _build_checkpointer()
    return _checkpointer


async def close_checkpointer() -> None:
    """Close the sqlite connection (if any) and forget the saver, so the
    next get_checkpointer() builds a fresh one — used at app shutdown, and
    by tests to simulate a process restart against the same sqlite file.
    """
    global _checkpointer, _sqlite_conn
    if _sqlite_conn is not None:
        await _sqlite_conn.close()
        _sqlite_conn = None
    _checkpointer = None
