"""Tests for external vector storage adapters (Weaviate, Elasticsearch).

Tests registration, configuration, naming, and adapter logic using mocked
client libraries — no real Weaviate or Elasticsearch instance required.
"""

import sys
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# STORAGES registration tests (no client libs needed)
# ---------------------------------------------------------------------------


class TestSTORAGESRegistration:
    """Verify adapters are registered in LightRAG's STORAGES dict."""

    def test_weaviate_registered_in_storages(self):
        from lightrag.kg import STORAGES

        assert "WeaviateVectorDBStorage" in STORAGES
        assert STORAGES["WeaviateVectorDBStorage"] == "inforag.storage.weaviate_vector"

    def test_elastic_registered_in_storages(self):
        from lightrag.kg import STORAGES

        assert "ElasticVectorDBStorage" in STORAGES
        assert STORAGES["ElasticVectorDBStorage"] == "inforag.storage.elastic_vector"

    def test_registration_uses_absolute_paths(self):
        """Absolute paths (no leading dot) so lazy_external_import works."""
        from lightrag.kg import STORAGES

        for name in ("WeaviateVectorDBStorage", "ElasticVectorDBStorage"):
            path = STORAGES[name]
            assert not path.startswith("."), f"{name} should use absolute module path"


# ---------------------------------------------------------------------------
# storage_backends.py registry tests
# ---------------------------------------------------------------------------


class TestStorageBackendsRegistry:
    """Verify adapters appear in InfoRAG's storage backend registry."""

    def test_weaviate_in_vector_backends(self):
        from inforag.storage_backends import VECTOR_BACKENDS

        info = VECTOR_BACKENDS["WeaviateVectorDBStorage"]
        assert info.name == "Weaviate"
        assert info.is_local is False
        assert "WEAVIATE_URL" in info.required_env_vars

    def test_elastic_in_vector_backends(self):
        from inforag.storage_backends import VECTOR_BACKENDS

        info = VECTOR_BACKENDS["ElasticVectorDBStorage"]
        assert info.name == "Elasticsearch"
        assert info.is_local is False
        assert "ELASTICSEARCH_URL" in info.required_env_vars

    def test_vector_backends_count(self):
        from inforag.storage_backends import VECTOR_BACKENDS

        assert len(VECTOR_BACKENDS) == 8  # 6 original + Weaviate + Elasticsearch


# ---------------------------------------------------------------------------
# Weaviate adapter unit tests (mocked client)
# ---------------------------------------------------------------------------


class TestWeaviateAdapter:
    """Test WeaviateVectorDBStorage with mocked weaviate-client."""

    @pytest.fixture(autouse=True)
    def mock_weaviate(self):
        """Mock the weaviate module so the adapter can be imported."""
        mock_wv = MagicMock()
        mock_wv.auth.AuthApiKey = MagicMock

        modules = {
            "weaviate": mock_wv,
            "weaviate.auth": mock_wv.auth,
            "weaviate.classes": MagicMock(),
            "weaviate.classes.config": MagicMock(),
            "weaviate.classes.data": MagicMock(),
            "weaviate.classes.query": MagicMock(),
        }
        with patch.dict(sys.modules, modules):
            # Force re-import to pick up mocked modules
            if "inforag.storage.weaviate_vector" in sys.modules:
                del sys.modules["inforag.storage.weaviate_vector"]
            yield mock_wv

    def _make_adapter(self, namespace="entities", workspace="test_ws"):
        from inforag.storage.weaviate_vector import WeaviateVectorDBStorage

        embed_func = MagicMock()
        embed_func.embedding_dim = 1536
        embed_func.model_name = "text-embedding-3-small"

        global_config = {
            "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
            "embedding_batch_num": 32,
            "working_dir": "/tmp/test",
        }

        return WeaviateVectorDBStorage(
            namespace=namespace,
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
            meta_fields={"content", "entity_name", "source_id"},
        )

    def test_collection_naming(self):
        adapter = self._make_adapter(namespace="entities", workspace="ws1")
        assert adapter.collection_name.startswith("Lightrag_vdb_entities_")
        assert "_" in adapter.collection_name
        # No dots or hyphens
        assert "." not in adapter.collection_name
        assert "-" not in adapter.collection_name

    def test_workspace_default(self):
        adapter = self._make_adapter(workspace="")
        assert adapter.effective_workspace == "_default"

    def test_workspace_set(self):
        adapter = self._make_adapter(workspace="my_workspace")
        assert adapter.effective_workspace == "my_workspace"

    def test_uuid_deterministic(self):
        adapter = self._make_adapter()
        uuid1 = adapter._to_uuid("doc-123")
        uuid2 = adapter._to_uuid("doc-123")
        assert uuid1 == uuid2
        # Valid UUID format
        uuid.UUID(uuid1)

    def test_uuid_unique_per_id(self):
        adapter = self._make_adapter()
        uuid1 = adapter._to_uuid("doc-1")
        uuid2 = adapter._to_uuid("doc-2")
        assert uuid1 != uuid2

    def test_cosine_threshold_required(self):
        from inforag.storage.weaviate_vector import WeaviateVectorDBStorage

        embed_func = MagicMock()
        embed_func.embedding_dim = 1536
        global_config = {"vector_db_storage_cls_kwargs": {}, "embedding_batch_num": 32}

        with pytest.raises(ValueError, match="cosine_better_than_threshold"):
            WeaviateVectorDBStorage(
                namespace="test", global_config=global_config,
                embedding_func=embed_func,
            )

    def test_meta_fields_stored(self):
        adapter = self._make_adapter()
        assert "content" in adapter.meta_fields
        assert "entity_name" in adapter.meta_fields


# ---------------------------------------------------------------------------
# Elasticsearch adapter unit tests (mocked client)
# ---------------------------------------------------------------------------


class TestElasticAdapter:
    """Test ElasticVectorDBStorage with mocked elasticsearch client."""

    @pytest.fixture(autouse=True)
    def mock_elasticsearch(self):
        """Mock the elasticsearch module."""
        mock_es = MagicMock()
        mock_es.AsyncElasticsearch = MagicMock
        mock_es.helpers = MagicMock()
        mock_es.helpers.async_bulk = AsyncMock()

        modules = {
            "elasticsearch": mock_es,
            "elasticsearch.helpers": mock_es.helpers,
        }
        with patch.dict(sys.modules, modules):
            if "inforag.storage.elastic_vector" in sys.modules:
                del sys.modules["inforag.storage.elastic_vector"]
            yield mock_es

    def _make_adapter(self, namespace="entities", workspace="test_ws"):
        from inforag.storage.elastic_vector import ElasticVectorDBStorage

        embed_func = MagicMock()
        embed_func.embedding_dim = 1536
        embed_func.model_name = "text-embedding-3-small"

        global_config = {
            "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
            "embedding_batch_num": 32,
            "working_dir": "/tmp/test",
        }

        return ElasticVectorDBStorage(
            namespace=namespace,
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
            meta_fields={"content", "entity_name", "source_id"},
        )

    def test_index_naming(self):
        adapter = self._make_adapter(namespace="entities", workspace="ws1")
        assert adapter.index_name.startswith("lightrag_vdb_entities_")
        # All lowercase
        assert adapter.index_name == adapter.index_name.lower()
        # No dots
        assert "." not in adapter.index_name

    def test_workspace_default(self):
        adapter = self._make_adapter(workspace="")
        assert adapter.effective_workspace == "_default"

    def test_workspace_set(self):
        adapter = self._make_adapter(workspace="my_workspace")
        assert adapter.effective_workspace == "my_workspace"

    def test_cosine_threshold_required(self):
        from inforag.storage.elastic_vector import ElasticVectorDBStorage

        embed_func = MagicMock()
        embed_func.embedding_dim = 1536
        global_config = {"vector_db_storage_cls_kwargs": {}, "embedding_batch_num": 32}

        with pytest.raises(ValueError, match="cosine_better_than_threshold"):
            ElasticVectorDBStorage(
                namespace="test", global_config=global_config,
                embedding_func=embed_func,
            )

    def test_meta_fields_stored(self):
        adapter = self._make_adapter()
        assert "content" in adapter.meta_fields
        assert "entity_name" in adapter.meta_fields

    def test_different_namespaces_different_indices(self):
        entities = self._make_adapter(namespace="entities")
        relationships = self._make_adapter(namespace="relationships")
        chunks = self._make_adapter(namespace="chunks")
        assert entities.index_name != relationships.index_name
        assert relationships.index_name != chunks.index_name


# ---------------------------------------------------------------------------
# Import error handling tests
# ---------------------------------------------------------------------------


class TestImportErrors:
    """Verify clear errors when client libraries are not installed."""

    def test_weaviate_import_error_message(self):
        # Temporarily remove weaviate from modules to simulate missing lib
        saved = {}
        for key in list(sys.modules.keys()):
            if key.startswith("weaviate") or key == "inforag.storage.weaviate_vector":
                saved[key] = sys.modules.pop(key)

        try:
            with patch.dict(sys.modules, {"weaviate": None,
                                          "weaviate.classes": None,
                                          "weaviate.classes.config": None,
                                          "weaviate.classes.data": None,
                                          "weaviate.classes.query": None}):
                if "inforag.storage.weaviate_vector" in sys.modules:
                    del sys.modules["inforag.storage.weaviate_vector"]

                # Module should still be importable (guarded import)
                import importlib
                mod = importlib.import_module("inforag.storage.weaviate_vector")
                assert hasattr(mod, "WeaviateVectorDBStorage")

                # But instantiation should fail with clear message
                embed_func = MagicMock()
                embed_func.embedding_dim = 1536
                with pytest.raises(ImportError, match="weaviate-client"):
                    mod.WeaviateVectorDBStorage(
                        namespace="test",
                        global_config={"vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2}},
                        embedding_func=embed_func,
                    )
        finally:
            sys.modules.update(saved)

    def test_elastic_import_error_message(self):
        saved = {}
        for key in list(sys.modules.keys()):
            if key.startswith("elasticsearch") or key == "inforag.storage.elastic_vector":
                saved[key] = sys.modules.pop(key)

        try:
            with patch.dict(sys.modules, {"elasticsearch": None,
                                          "elasticsearch.helpers": None}):
                if "inforag.storage.elastic_vector" in sys.modules:
                    del sys.modules["inforag.storage.elastic_vector"]

                import importlib
                mod = importlib.import_module("inforag.storage.elastic_vector")
                assert hasattr(mod, "ElasticVectorDBStorage")

                embed_func = MagicMock()
                embed_func.embedding_dim = 1536
                with pytest.raises(ImportError, match="elasticsearch"):
                    mod.ElasticVectorDBStorage(
                        namespace="test",
                        global_config={"vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2}},
                        embedding_func=embed_func,
                    )
        finally:
            sys.modules.update(saved)
