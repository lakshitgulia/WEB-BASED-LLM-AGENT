import uuid
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import ForeignKey, create_engine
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

    session: Mapped["Session"] = relationship(back_populates="messages")
    citations: Mapped[list["CitationRecord"]] = relationship(back_populates="message", cascade="all, delete-orphan")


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


@lru_cache
def get_engine():
    settings = get_settings()
    connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
    engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
    Base.metadata.create_all(engine)
    return engine


@lru_cache
def get_session_factory():
    return sessionmaker(bind=get_engine())


def ensure_session(
    session_id: str | None = None,
    user_id: str | None = None,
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
        row = Session(session_id=session_id or uuid.uuid4().hex, user_id=user_id, title=title)
        db.add(row)
        db.commit()
        return row.session_id


def append_message(
    session_id: str,
    role: str,
    content: str,
    citations: list[dict] | None = None,
    session_factory=None,
) -> str:
    factory = session_factory or get_session_factory()
    with factory() as db:
        message = Message(session_id=session_id, role=role, content=content)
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
        db.commit()
        return message.message_id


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
                "citations": [
                    {
                        "citation_id": citation.citation_id,
                        "url": citation.url,
                        "title": citation.title,
                        "snippet": citation.snippet,
                    }
                    for citation in message.citations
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
