import uuid
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import ForeignKey, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from app.config import get_settings


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Session(Base):
    """One row per conversation (DPR §4.3)."""

    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(primary_key=True, default=lambda: uuid.uuid4().hex)
    user_id: Mapped[str | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    title: Mapped[str | None] = mapped_column(default=None)

    messages: Mapped[list["Message"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class Message(Base):
    """Every user/assistant turn (DPR §4.3)."""

    __tablename__ = "messages"

    message_id: Mapped[str] = mapped_column(primary_key=True, default=lambda: uuid.uuid4().hex)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.session_id"))
    role: Mapped[str] = mapped_column()  # "user" | "assistant"
    content: Mapped[str] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(default=_now)
    # Phase 9 gap closure (DPR's own already-flagged gap): DPR §20.6's
    # "ran" / "failed" / "skipped_doc_only" graph-state value, persisted so
    # a reloaded past turn still shows what actually happened with web
    # search -- previously only lived in-memory for the duration of one
    # turn. None on a user message and on any turn from before this
    # column existed (see get_engine()'s migration).
    web_search_status: Mapped[str | None] = mapped_column(default=None)

    session: Mapped["Session"] = relationship(back_populates="messages")
    citations: Mapped[list["CitationRecord"]] = relationship(back_populates="message", cascade="all, delete-orphan")
    sources_consulted: Mapped[list["ConsultedSourceRecord"]] = relationship(
        back_populates="message", cascade="all, delete-orphan"
    )


class CitationRecord(Base):
    """References attached to an assistant message (DPR §4.3).

    Named CitationRecord (not Citation) to avoid colliding with the
    Pydantic API model of the same name in app.schemas.
    """

    __tablename__ = "citations"

    citation_id: Mapped[str] = mapped_column(primary_key=True, default=lambda: uuid.uuid4().hex)
    message_id: Mapped[str] = mapped_column(ForeignKey("messages.message_id"))
    url: Mapped[str] = mapped_column()
    title: Mapped[str] = mapped_column()
    snippet: Mapped[str | None] = mapped_column(default=None)

    message: Mapped["Message"] = relationship(back_populates="citations")


class ConsultedSourceRecord(Base):
    """The full ranked top-10 search results for an assistant message (DPR
    §9) — a superset of its citations. Persisted (not just returned live)
    so reopening a past session still shows what was actually searched,
    not just what got cited.
    """

    __tablename__ = "consulted_sources"

    consulted_source_id: Mapped[str] = mapped_column(primary_key=True, default=lambda: uuid.uuid4().hex)
    message_id: Mapped[str] = mapped_column(ForeignKey("messages.message_id"))
    rank: Mapped[int] = mapped_column()
    url: Mapped[str] = mapped_column()
    title: Mapped[str] = mapped_column()

    message: Mapped["Message"] = relationship(back_populates="sources_consulted")


def _ensure_web_search_status_column(engine) -> None:
    """Phase 9 gap closure: Base.metadata.create_all() only issues CREATE
    TABLE for tables that don't exist yet -- it never alters an already-
    existing table's columns. A database from before this column existed
    (this project's own local app.db, with real session history, is one)
    would otherwise be missing it forever, and the first read/write would
    fail with "no such column". One idempotent ALTER TABLE, checked via
    inspect() so it only ever runs when the column is genuinely absent --
    a fresh database gets it directly from create_all() above instead,
    making this a no-op there. Not a general migration framework
    (Alembic): this project has exactly one schema change so far, and
    versioned migration history/rollback isn't a real need at that scale.
    """
    inspector = inspect(engine)
    columns = {col["name"] for col in inspector.get_columns("messages")}
    if "web_search_status" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE messages ADD COLUMN web_search_status TEXT"))


@lru_cache
def get_engine():
    settings = get_settings()
    connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
    engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
    Base.metadata.create_all(engine)
    _ensure_web_search_status_column(engine)
    return engine


@lru_cache
def get_session_factory():
    return sessionmaker(bind=get_engine())


def ensure_session(
    session_id: str | None = None,
    title: str | None = None,
    session_factory=None,
) -> str:
    """Get-or-create: returns an existing session's id unchanged, or creates
    and returns a new one if session_id is None or not found.
    """
    factory = session_factory or get_session_factory()
    with factory() as db:
        if session_id is not None:
            existing = db.get(Session, session_id)
            if existing is not None:
                return existing.session_id
        row = Session(session_id=session_id or uuid.uuid4().hex, title=title)
        db.add(row)
        db.commit()
        return row.session_id


def append_message(
    session_id: str,
    role: str,
    content: str,
    citations: list[dict] | None = None,
    sources_consulted: list[dict] | None = None,
    web_search_status: str | None = None,
    session_factory=None,
) -> str:
    factory = session_factory or get_session_factory()
    with factory() as db:
        message = Message(session_id=session_id, role=role, content=content, web_search_status=web_search_status)
        db.add(message)
        db.flush()  # populate message.message_id before attaching citations
        for citation in citations or []:
            db.add(
                CitationRecord(
                    message_id=message.message_id,
                    url=citation["url"],
                    title=citation["title"],
                    snippet=citation.get("snippet"),
                )
            )
        for source in sources_consulted or []:
            db.add(
                ConsultedSourceRecord(
                    message_id=message.message_id,
                    rank=source["rank"],
                    url=source["url"],
                    title=source["title"],
                )
            )
        db.commit()
        return message.message_id


def _summary(session: Session) -> dict:
    """One session's sidebar row. "Last-updated" is the latest message's
    timestamp when the session has messages, falling back to creation time
    for one with none yet (e.g. orphaned momentarily mid-request, before
    delete_session_if_empty would clean it up on failure). A rename never
    touches it — only messages do.
    """
    updated_at = max((m.created_at for m in session.messages), default=session.created_at)
    return {"session_id": session.session_id, "title": session.title or "New chat", "updated_at": updated_at}


def list_sessions(session_factory=None) -> list[dict]:
    """List all sessions (id, title, last-updated), newest-active first — DPR
    §10 `GET /sessions`. No per-user filtering: there is no auth/user
    identity in scope (DPR §1), so every session belongs to the one user.
    """
    factory = session_factory or get_session_factory()
    with factory() as db:
        rows = [_summary(session) for session in db.query(Session).all()]
        rows.sort(key=lambda r: r["updated_at"], reverse=True)
        return rows


def rename_session(session_id: str, title: str, session_factory=None) -> dict | None:
    """Set a session's title (the sidebar's editable-title affordance) and
    return its updated summary, or None if the session doesn't exist.
    """
    factory = session_factory or get_session_factory()
    with factory() as db:
        row = db.get(Session, session_id)
        if row is None:
            return None
        row.title = title
        db.commit()
        return _summary(row)


def get_history(session_id: str, session_factory=None) -> list[dict]:
    factory = session_factory or get_session_factory()
    with factory() as db:
        messages = (
            db.query(Message)
            .filter(Message.session_id == session_id)
            .order_by(Message.created_at)
            .all()
        )
        return [
            {
                "message_id": message.message_id,
                "role": message.role,
                "content": message.content,
                "created_at": message.created_at,
                "web_search_status": message.web_search_status,
                "citations": [
                    {
                        "citation_id": citation.citation_id,
                        "url": citation.url,
                        "title": citation.title,
                        "snippet": citation.snippet,
                    }
                    for citation in message.citations
                ],
                "sources_consulted": [
                    {
                        "consulted_source_id": source.consulted_source_id,
                        "rank": source.rank,
                        "url": source.url,
                        "title": source.title,
                    }
                    for source in sorted(message.sources_consulted, key=lambda s: s.rank)
                ],
            }
            for message in messages
        ]


def delete_session(session_id: str, session_factory=None) -> None:
    factory = session_factory or get_session_factory()
    with factory() as db:
        row = db.get(Session, session_id)
        if row is not None:
            db.delete(row)  # cascades to messages and citations
            db.commit()


def delete_session_if_empty(session_id: str, session_factory=None) -> bool:
    """Roll back a just-created session row that never got a message —
    e.g. `ensure_session` created it, then the graph run raised before
    `persist_turn_node` could append anything. Only deletes when the
    session truly has zero messages, so it's safe to call even if some
    unrelated concurrent turn on the same id is mid-flight. Returns
    whether a row was actually deleted.
    """
    factory = session_factory or get_session_factory()
    with factory() as db:
        row = db.get(Session, session_id)
        if row is not None and len(row.messages) == 0:
            db.delete(row)
            db.commit()
            return True
        return False
