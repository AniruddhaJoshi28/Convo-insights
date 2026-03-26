"""Shared fixtures for integration tests.

These tests use real RAGAnything + LightRAG + NanoVectorDB + SQLite,
with only the external API calls (openai_complete_if_cache, openai_embed)
mocked at the LightRAG function boundary.

Uses session-scoped event loop because LightRAG creates global asyncio locks
that bind to the first event loop they're created in.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from inforag.config import Settings
from inforag.db.engine import Database
from inforag.services.kb_manager import KnowledgebaseManager
from inforag.services.rag_service import RAGService

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Session-scoped event loop — LightRAG's global locks require it
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def event_loop():
    """Override pytest-asyncio's default function-scoped event loop.

    LightRAG creates module-level singleton lock managers with asyncio.Lock
    objects.  These locks bind to the event loop when first created.  With
    function-scoped loops each test gets a new loop, making old locks fail
    with "Lock is bound to a different event loop".

    Session scope keeps one loop for all integration tests.
    """
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ---------------------------------------------------------------------------
# Fake LLM / Embedding functions (mock at LightRAG boundary)
# ---------------------------------------------------------------------------

async def fake_complete(*args, **kwargs):
    """Fake LLM completion — returns a simple response string."""
    return "This is a test LLM response."


async def fake_embed(texts, *args, **kwargs):
    """Fake embedding — returns deterministic float vectors."""
    dim = 1536
    return [[float(i % dim) / dim for i in range(dim)] for _ in texts]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def integration_settings(tmp_path):
    """Real Settings pointing to temp directories."""
    db_path = tmp_path / "test.db"
    return Settings(
        working_dir=str(tmp_path / "rag_storage"),
        upload_dir=str(tmp_path / "uploads"),
        parser_output_dir=str(tmp_path / "parser_output"),
        kb_storage_dir=str(tmp_path / "knowledgebases"),
        database_url=f"sqlite+aiosqlite:///{db_path}",
        llm_api_key="test-integration-key",
        llm_api_base="https://api.test.com/v1",
        llm_model="test-model",
        embedding_model="test-embed-model",
        embedding_api_key="test-embed-key",
        embedding_api_base="https://api.test.com/v1",
        embedding_dimensions=1536,
        embedding_max_tokens=8192,
        vision_model="test-vision-model",
        vision_api_key="test-vision-key",
        vision_api_base="https://api.test.com/v1",
        parser="text",
        api_key="",
        vector_storage="NanoVectorDBStorage",
    )


@pytest.fixture
async def integration_db(integration_settings):
    """Real SQLite database — creates tables, yields Database, disconnects."""
    db = Database()
    await db.connect(integration_settings.database_url)
    await db.create_tables()
    yield db
    await db.disconnect()


@pytest.fixture
def mock_llm_and_embedding():
    """Patch LightRAG's external API calls.

    Mocks:
    - lightrag.llm.openai.openai_complete_if_cache → fake_complete
    - lightrag.llm.openai.openai_complete → fake_complete
    """
    with (
        patch(
            "lightrag.llm.openai.openai_complete_if_cache",
            new_callable=lambda: lambda *a, **kw: AsyncMock(side_effect=fake_complete),
        ) as mock_llm,
        patch(
            "lightrag.llm.openai.openai_complete",
            new_callable=lambda: lambda *a, **kw: AsyncMock(side_effect=fake_complete),
        ) as mock_llm_main,
    ):
        yield {"llm": mock_llm, "llm_main": mock_llm_main}


@pytest.fixture
async def integration_kb_manager(integration_settings, integration_db, mock_llm_and_embedding):
    """Real KnowledgebaseManager with real DB and mocked LLM/embedding."""
    integration_settings.ensure_directories()
    manager = KnowledgebaseManager(integration_settings, integration_db)
    await manager.initialize()
    yield manager
    await manager.shutdown()


@pytest.fixture
async def integration_rag_service(integration_settings, mock_llm_and_embedding):
    """Real RAGService with mocked LLM/embedding."""
    integration_settings.ensure_directories()
    service = RAGService(integration_settings)
    await service.initialize()
    yield service
    await service.shutdown()
