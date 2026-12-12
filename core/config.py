import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Central configuration loaded from environment variables."""

    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY") or None
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    SQL_DB_PATH: str = os.getenv("SQL_DB_PATH", "parking_dynamic.db")
    STATIC_DOCS_PATH: str = os.getenv("STATIC_DOCS_PATH", "data/static_docs.json")
    MAX_SESSIONS: int = int(os.getenv("MAX_SESSIONS", "1000"))

    # Stage 2 admin agent service; leave ADMIN_AGENT_URL empty to only collect details
    ADMIN_AGENT_URL: str | None = os.getenv("ADMIN_AGENT_URL") or None
    ADMIN_AGENT_API_KEY: str | None = os.getenv("ADMIN_AGENT_API_KEY") or None


settings = Settings()
