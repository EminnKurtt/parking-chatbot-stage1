import os

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from core.config import settings


def pytest_collection_modifyitems(config, items):
    if os.getenv("OPENAI_API_KEY"):
        return
    skip_live = pytest.mark.skip(reason="OPENAI_API_KEY not set")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Temp SQLite file and no admin agent configured, for every test."""
    monkeypatch.setattr(settings, "SQL_DB_PATH", str(tmp_path / "parking.db"))
    monkeypatch.setattr(settings, "ADMIN_AGENT_URL", None)
    yield


@pytest.fixture
def fake_embeddings():
    return DeterministicFakeEmbedding(size=64)
