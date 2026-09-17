import pytest

from app.core.concurrency import run_chat_turn
from app.schemas import ChatRequest


class _Boom(Exception):
    pass


@pytest.mark.asyncio
async def test_new_session_is_rolled_back_when_the_graph_run_fails(mocker):
    """The bug fixed here: ensure_session() creates a Session row for a
    brand-new chat BEFORE the graph runs; if the graph then fails (e.g. a
    Tavily/Gemini error), that row used to sit in the database forever with
    zero messages — an orphaned, empty session. Now it's deleted.
    """
    mocker.patch("app.memory.chat_log.ensure_session", return_value="new-session-id")
    delete_if_empty = mocker.patch("app.memory.chat_log.delete_session_if_empty")
    mocker.patch("app.core.concurrency.run", side_effect=_Boom("search API down"))

    with pytest.raises(_Boom):
        await run_chat_turn(ChatRequest(message="hello"))

    delete_if_empty.assert_called_once_with("new-session-id")


@pytest.mark.asyncio
async def test_existing_session_is_not_touched_when_the_graph_run_fails(mocker):
    """A follow-up message in an EXISTING session (with real prior history)
    must never be rolled back on failure — only sessions this call itself
    just created.
    """
    mocker.patch("app.memory.chat_log.ensure_session", return_value="existing-session-id")
    delete_if_empty = mocker.patch("app.memory.chat_log.delete_session_if_empty")
    mocker.patch("app.core.concurrency.run", side_effect=_Boom("search API down"))

    with pytest.raises(_Boom):
        await run_chat_turn(ChatRequest(message="follow-up", session_id="existing-session-id"))

    delete_if_empty.assert_not_called()


@pytest.mark.asyncio
async def test_new_session_gets_a_title_from_the_first_message(mocker):
    ensure_session = mocker.patch("app.memory.chat_log.ensure_session", return_value="new-session-id")
    mocker.patch(
        "app.core.concurrency.run",
        return_value={"answer": "hi", "citations": [], "ranked_results": []},
    )

    await run_chat_turn(ChatRequest(message="What's the weather like in Tokyo right now?"))

    ensure_session.assert_called_once_with(None, title="What's the weather like in Tokyo right now?")


@pytest.mark.asyncio
async def test_existing_session_does_not_get_its_title_overwritten(mocker):
    ensure_session = mocker.patch("app.memory.chat_log.ensure_session", return_value="existing-session-id")
    mocker.patch(
        "app.core.concurrency.run",
        return_value={"answer": "hi", "citations": [], "ranked_results": []},
    )

    await run_chat_turn(ChatRequest(message="a follow-up question", session_id="existing-session-id"))

    ensure_session.assert_called_once_with("existing-session-id", title=None)
