import os

from app import config
from app.config import Settings, _export_tracing_env


def _settings(**overrides):
    return Settings(_env_file=None, **overrides)


def test_env_file_tracing_settings_reach_the_process_environment(monkeypatch):
    """Regression: LangSmith only reads os.environ, so tracing configured in
    .env (i.e. only in Settings) traced nothing.
    """
    for name in ("LANGCHAIN_TRACING_V2", "LANGCHAIN_PROJECT", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    _export_tracing_env(_settings(LANGCHAIN_TRACING_V2=True, LANGCHAIN_PROJECT="proj-x", LANGCHAIN_API_KEY="k"))

    assert (os.environ["LANGCHAIN_TRACING_V2"], os.environ["LANGCHAIN_PROJECT"], os.environ["LANGCHAIN_API_KEY"]) == ("true", "proj-x", "k")


def test_an_already_set_environment_variable_wins(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    _export_tracing_env(_settings(LANGCHAIN_TRACING_V2=True))
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"


def test_an_unset_api_key_is_not_exported_as_an_empty_string(monkeypatch):
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    _export_tracing_env(_settings())
    assert "LANGCHAIN_API_KEY" not in os.environ


def test_nothing_is_exported_while_tracing_is_disabled(monkeypatch):
    monkeypatch.delenv("LANGCHAIN_PROJECT", raising=False)
    _export_tracing_env(_settings(LANGCHAIN_TRACING_V2=False, LANGCHAIN_API_KEY="secret"))
    assert "LANGCHAIN_PROJECT" not in os.environ and os.environ.get("LANGCHAIN_API_KEY") != "secret"


def test_get_settings_performs_the_export(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.delenv("LANGCHAIN_PROJECT", raising=False)
    config.get_settings.cache_clear()
    try:
        config.get_settings()
        assert os.environ["LANGCHAIN_PROJECT"]
    finally:
        config.get_settings.cache_clear()
