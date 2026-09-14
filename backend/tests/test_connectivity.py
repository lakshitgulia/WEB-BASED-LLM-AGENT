import os

import pytest

from app.config import Settings

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


@pytest.mark.skipif(not GOOGLE_API_KEY, reason="GOOGLE_API_KEY not set")
def test_gemini_connectivity():
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY)
    response = llm.invoke("Reply with exactly one word: OK")
    assert response.content


@pytest.mark.skipif(not TAVILY_API_KEY, reason="TAVILY_API_KEY not set")
def test_tavily_connectivity():
    from langchain_tavily import TavilySearch

    search = TavilySearch(max_results=1, tavily_api_key=TAVILY_API_KEY)
    result = search.invoke({"query": "test"})
    assert result is not None


def test_langsmith_env_vars_read_into_config():
    settings = Settings(
        LANGCHAIN_TRACING_V2=True,
        LANGCHAIN_API_KEY="dummy-key",
        LANGCHAIN_PROJECT="dummy-project",
    )
    assert settings.LANGCHAIN_TRACING_V2 is True
    assert settings.LANGCHAIN_API_KEY == "dummy-key"
    assert settings.LANGCHAIN_PROJECT == "dummy-project"


def test_langsmith_defaults_when_unset():
    settings = Settings(_env_file=None)
    assert settings.LANGCHAIN_TRACING_V2 is False
    assert settings.LANGCHAIN_API_KEY is None
    assert settings.LANGCHAIN_PROJECT == "web-grounded-rag-assistant"
