from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # External API keys — optional at startup; required only when the
    # corresponding service is actually called.
    GOOGLE_API_KEY: Optional[str] = None
    TAVILY_API_KEY: Optional[str] = None
    LANGCHAIN_API_KEY: Optional[str] = None

    # LangSmith tracing
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_PROJECT: str = "web-grounded-rag-assistant"

    # Persistence
    DATABASE_URL: str = "sqlite:///./app.db"
    REDIS_URL: str = "redis://localhost:6379/0"


@lru_cache
def get_settings() -> Settings:
    return Settings()
