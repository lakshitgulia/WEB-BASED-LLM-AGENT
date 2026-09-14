from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.memory import chat_log


def _isolated_session_factory():
    """A fresh in-memory SQLite DB per test, independent of the process-
    global (lru_cache'd) engine/session-factory that production code uses.
    """
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    chat_log.Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


def test_ensure_session_creates_a_new_session_when_none_given():
    factory = _isolated_session_factory()

    session_id = chat_log.ensure_session(session_factory=factory)

    assert session_id
    with factory() as db:
        assert db.get(chat_log.Session, session_id) is not None


def test_ensure_session_is_idempotent_for_an_existing_id():
    factory = _isolated_session_factory()

    first = chat_log.ensure_session(session_factory=factory)
    second = chat_log.ensure_session(session_id=first, session_factory=factory)

    assert first == second
    with factory() as db:
        assert db.query(chat_log.Session).count() == 1


def test_ensure_session_creates_under_a_client_supplied_id_if_unknown():
    factory = _isolated_session_factory()

    session_id = chat_log.ensure_session(session_id="client-chosen-id", session_factory=factory)

    assert session_id == "client-chosen-id"


def test_append_message_and_get_history_round_trip_with_citations():
    factory = _isolated_session_factory()
    session_id = chat_log.ensure_session(session_factory=factory)

    chat_log.append_message(session_id, role="user", content="What is quantum computing?", session_factory=factory)
    chat_log.append_message(
        session_id,
        role="assistant",
        content="Quantum computing uses qubits [1].",
        citations=[{"url": "https://example.com/qc", "title": "QC Basics", "snippet": "Qubits are..."}],
        session_factory=factory,
    )

    history = chat_log.get_history(session_id, session_factory=factory)

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "What is quantum computing?"
    assert history[0]["citations"] == []
    assert history[1]["role"] == "assistant"
    assert len(history[1]["citations"]) == 1
    assert history[1]["citations"][0]["url"] == "https://example.com/qc"
    assert history[1]["citations"][0]["snippet"] == "Qubits are..."


def test_get_history_is_ordered_by_time():
    factory = _isolated_session_factory()
    session_id = chat_log.ensure_session(session_factory=factory)

    chat_log.append_message(session_id, role="user", content="first", session_factory=factory)
    chat_log.append_message(session_id, role="assistant", content="second", session_factory=factory)
    chat_log.append_message(session_id, role="user", content="third", session_factory=factory)

    history = chat_log.get_history(session_id, session_factory=factory)

    assert [m["content"] for m in history] == ["first", "second", "third"]


def test_get_history_only_returns_messages_for_that_session():
    factory = _isolated_session_factory()
    session_a = chat_log.ensure_session(session_factory=factory)
    session_b = chat_log.ensure_session(session_factory=factory)

    chat_log.append_message(session_a, role="user", content="in session A", session_factory=factory)
    chat_log.append_message(session_b, role="user", content="in session B", session_factory=factory)

    history_a = chat_log.get_history(session_a, session_factory=factory)

    assert len(history_a) == 1
    assert history_a[0]["content"] == "in session A"


def test_delete_session_removes_session_and_cascades_to_messages_and_citations():
    factory = _isolated_session_factory()
    session_id = chat_log.ensure_session(session_factory=factory)
    chat_log.append_message(
        session_id,
        role="assistant",
        content="answer [1]",
        citations=[{"url": "https://example.com", "title": "T"}],
        session_factory=factory,
    )

    chat_log.delete_session(session_id, session_factory=factory)

    with factory() as db:
        assert db.get(chat_log.Session, session_id) is None
        assert db.query(chat_log.Message).count() == 0
        assert db.query(chat_log.CitationRecord).count() == 0


def test_delete_session_is_a_noop_for_an_unknown_id():
    factory = _isolated_session_factory()
    chat_log.delete_session("does-not-exist", session_factory=factory)  # must not raise
