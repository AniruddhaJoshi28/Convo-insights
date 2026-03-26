"""Integration tests for RAG initialization.

Tests the 5 bugs found during live API testing — all were at the
InfoRAG ↔ LightRAG integration boundary that unit tests never exercised.
"""

import pytest

from inforag.services.kb_manager import KnowledgebaseManager
from inforag.services.rag_service import RAGService

pytestmark = pytest.mark.integration


class TestKBManagerRAGInit:
    """Test RAG initialization through KnowledgebaseManager."""

    async def test_rag_init_creates_lightrag(self, integration_kb_manager):
        """After _ensure_rag_initialized(), kb.rag.lightrag is not None."""
        kb = await integration_kb_manager.create_kb("test-init-kb")
        await integration_kb_manager._ensure_rag_initialized(kb)

        assert kb.rag is not None
        assert kb.rag.lightrag is not None
        assert kb._initialized is True

    async def test_rag_init_without_parser(self, integration_kb_manager):
        """RAG initializes even without parser installed (parser check bypassed)."""
        kb = await integration_kb_manager.create_kb("test-parser-bypass")
        await integration_kb_manager._ensure_rag_initialized(kb)

        # Parser installation check was bypassed
        assert kb.rag._parser_installation_checked is True
        assert kb._initialized is True

    async def test_embedding_func_has_func_attribute(self, integration_kb_manager):
        """_create_embedding_func() returns EmbeddingFunc with .func attribute."""
        embed_func = integration_kb_manager._create_embedding_func()

        assert hasattr(embed_func, "func"), "EmbeddingFunc must have .func attribute"
        assert callable(embed_func.func)

    async def test_embedding_func_dimensions(self, integration_kb_manager):
        """Embedding func has correct embedding_dim and max_token_size."""
        embed_func = integration_kb_manager._create_embedding_func()

        assert embed_func.embedding_dim == 1536
        assert embed_func.max_token_size == 8192

    async def test_llm_func_is_openai_complete(self, integration_kb_manager):
        """_create_llm_func() returns openai_complete directly (not a wrapper)."""
        from lightrag.llm.openai import openai_complete

        llm_func = integration_kb_manager._create_llm_func()
        assert llm_func is openai_complete

    async def test_lightrag_kwargs_include_model_name(self, integration_kb_manager):
        """llm_model_name is passed through to LightRAG config."""
        kb = await integration_kb_manager.create_kb("test-model-name")
        await integration_kb_manager._ensure_rag_initialized(kb)

        # LightRAG stores model name in its global config
        config = kb.rag.lightrag.llm_model_name
        assert config == "test-model"

    async def test_lightrag_kwargs_include_api_credentials(self, integration_kb_manager):
        """llm_model_kwargs with api_key and base_url are passed to LightRAG."""
        kb = await integration_kb_manager.create_kb("test-creds")
        await integration_kb_manager._ensure_rag_initialized(kb)

        model_kwargs = kb.rag.lightrag.llm_model_kwargs
        assert model_kwargs["api_key"] == "test-integration-key"
        assert model_kwargs["base_url"] == "https://api.test.com/v1"

    async def test_vector_storage_passed_to_lightrag(self, integration_kb_manager):
        """vector_storage setting reaches LightRAG."""
        kb = await integration_kb_manager.create_kb("test-vector")
        await integration_kb_manager._ensure_rag_initialized(kb)

        # NanoVectorDBStorage is set by default in integration_settings
        assert kb.rag.lightrag.vector_storage == "NanoVectorDBStorage"


class TestRAGServiceInit:
    """Test RAG initialization through RAGService."""

    async def test_rag_service_initializes(self, integration_rag_service):
        """RAGService.initialize() creates a working RAG instance."""
        assert integration_rag_service.is_ready
        assert integration_rag_service.rag is not None
        assert integration_rag_service.rag.lightrag is not None
