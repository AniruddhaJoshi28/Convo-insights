"""Tests for storage backend registries, helpers, and the discovery endpoint."""

import os
from unittest.mock import patch

from inforag.config import Settings
from inforag.storage_backends import (
    ALL_REGISTRIES,
    DOC_STATUS_BACKENDS,
    GRAPH_BACKENDS,
    KV_BACKENDS,
    VECTOR_BACKENDS,
    StorageBackendInfo,
    get_all_storage_info,
    get_storage_info,
    is_local_storage,
)

# ── Registry Tests ──────────────────────────────────────────────


class TestStorageBackendRegistries:
    """Verify each registry has the correct backends listed."""

    def test_vector_backends_count(self):
        assert len(VECTOR_BACKENDS) == 8

    def test_graph_backends_count(self):
        assert len(GRAPH_BACKENDS) == 5

    def test_kv_backends_count(self):
        assert len(KV_BACKENDS) == 4

    def test_doc_status_backends_count(self):
        assert len(DOC_STATUS_BACKENDS) == 4

    def test_all_registries_has_four_dimensions(self):
        assert set(ALL_REGISTRIES.keys()) == {"vector", "graph", "kv", "doc_status"}

    def test_vector_backend_keys(self):
        expected = {
            "NanoVectorDBStorage", "FaissVectorDBStorage", "PGVectorStorage",
            "MilvusVectorDBStorage", "QdrantVectorDBStorage", "MongoVectorDBStorage",
            "WeaviateVectorDBStorage", "ElasticVectorDBStorage",
        }
        assert set(VECTOR_BACKENDS.keys()) == expected

    def test_graph_backend_keys(self):
        expected = {"NetworkXStorage", "Neo4JStorage", "PGGraphStorage", "MongoGraphStorage", "NullGraphStorage"}
        assert set(GRAPH_BACKENDS.keys()) == expected

    def test_kv_backend_keys(self):
        expected = {"JsonKVStorage", "PGKVStorage", "MongoKVStorage", "RedisKVStorage"}
        assert set(KV_BACKENDS.keys()) == expected

    def test_doc_status_backend_keys(self):
        expected = {
            "JsonDocStatusStorage", "PGDocStatusStorage",
            "MongoDocStatusStorage", "RedisDocStatusStorage",
        }
        assert set(DOC_STATUS_BACKENDS.keys()) == expected

    def test_all_entries_are_storage_backend_info(self):
        for dim, registry in ALL_REGISTRIES.items():
            for cls_name, info in registry.items():
                assert isinstance(info, StorageBackendInfo), f"{dim}/{cls_name}"
                assert info.name, f"Missing name: {dim}/{cls_name}"
                assert info.class_name == cls_name, f"Key mismatch: {dim}/{cls_name}"

    def test_file_based_defaults_are_local(self):
        assert VECTOR_BACKENDS["NanoVectorDBStorage"].is_local is True
        assert VECTOR_BACKENDS["FaissVectorDBStorage"].is_local is True
        assert GRAPH_BACKENDS["NetworkXStorage"].is_local is True
        assert KV_BACKENDS["JsonKVStorage"].is_local is True
        assert DOC_STATUS_BACKENDS["JsonDocStatusStorage"].is_local is True

    def test_remote_backends_are_not_local(self):
        assert VECTOR_BACKENDS["QdrantVectorDBStorage"].is_local is False
        assert GRAPH_BACKENDS["Neo4JStorage"].is_local is False
        assert KV_BACKENDS["PGKVStorage"].is_local is False
        assert DOC_STATUS_BACKENDS["PGDocStatusStorage"].is_local is False

    def test_neo4j_requires_env_vars(self):
        info = GRAPH_BACKENDS["Neo4JStorage"]
        assert "NEO4J_URI" in info.required_env_vars
        assert "NEO4J_USERNAME" in info.required_env_vars
        assert "NEO4J_PASSWORD" in info.required_env_vars

    def test_redis_kv_requires_redis_uri(self):
        info = KV_BACKENDS["RedisKVStorage"]
        assert "REDIS_URI" in info.required_env_vars


# ── Helper Function Tests ───────────────────────────────────────


class TestIsLocalStorage:
    def test_local_backends(self):
        assert is_local_storage("NanoVectorDBStorage") is True
        assert is_local_storage("FaissVectorDBStorage") is True
        assert is_local_storage("NetworkXStorage") is True
        assert is_local_storage("JsonKVStorage") is True
        assert is_local_storage("JsonDocStatusStorage") is True

    def test_remote_backends(self):
        assert is_local_storage("QdrantVectorDBStorage") is False
        assert is_local_storage("Neo4JStorage") is False
        assert is_local_storage("PGKVStorage") is False
        assert is_local_storage("PGDocStatusStorage") is False
        assert is_local_storage("RedisKVStorage") is False

    def test_unknown_defaults_to_local(self):
        assert is_local_storage("UnknownStorage") is True


class TestGetStorageInfo:
    def test_known_backend(self):
        info = get_storage_info("graph", "Neo4JStorage")
        assert info is not None
        assert info.name == "Neo4j"
        assert info.is_local is False

    def test_unknown_backend_returns_none(self):
        assert get_storage_info("graph", "FooBarStorage") is None

    def test_unknown_dimension_returns_none(self):
        assert get_storage_info("nonexistent", "NetworkXStorage") is None


class TestGetAllStorageInfo:
    def test_default_config_all_local(self):
        result = get_all_storage_info(
            vector_storage="NanoVectorDBStorage",
            graph_storage="NetworkXStorage",
            kv_storage="JsonKVStorage",
            doc_status_storage="JsonDocStatusStorage",
        )
        assert result["all_remote"] is False
        assert result["scaling_ready"] is False
        assert result["vector"]["is_local"] is True
        assert result["graph"]["is_local"] is True
        assert result["kv"]["is_local"] is True
        assert result["doc_status"]["is_local"] is True

    def test_all_remote_config(self):
        result = get_all_storage_info(
            vector_storage="QdrantVectorDBStorage",
            graph_storage="Neo4JStorage",
            kv_storage="PGKVStorage",
            doc_status_storage="PGDocStatusStorage",
        )
        assert result["all_remote"] is True
        assert result["scaling_ready"] is True
        assert result["vector"]["is_local"] is False
        assert result["graph"]["is_local"] is False

    def test_mixed_config_not_scaling_ready(self):
        result = get_all_storage_info(
            vector_storage="QdrantVectorDBStorage",
            graph_storage="NetworkXStorage",  # local
            kv_storage="PGKVStorage",
            doc_status_storage="PGDocStatusStorage",
        )
        assert result["all_remote"] is False
        assert result["scaling_ready"] is False

    def test_active_flags_correct(self):
        result = get_all_storage_info(
            vector_storage="QdrantVectorDBStorage",
            graph_storage="Neo4JStorage",
            kv_storage="JsonKVStorage",
            doc_status_storage="JsonDocStatusStorage",
        )
        # Check vector dimension
        active_v = [b for b in result["vector"]["backends"] if b["is_active"]]
        assert len(active_v) == 1
        assert active_v[0]["class_name"] == "QdrantVectorDBStorage"

        # Check graph dimension
        active_g = [b for b in result["graph"]["backends"] if b["is_active"]]
        assert len(active_g) == 1
        assert active_g[0]["class_name"] == "Neo4JStorage"

    def test_env_vars_detected(self):
        with patch.dict(os.environ, {"NEO4J_URI": "bolt://localhost:7687"}):
            result = get_all_storage_info(
                vector_storage="NanoVectorDBStorage",
                graph_storage="Neo4JStorage",
                kv_storage="JsonKVStorage",
                doc_status_storage="JsonDocStatusStorage",
            )
            neo4j = next(
                b for b in result["graph"]["backends"]
                if b["class_name"] == "Neo4JStorage"
            )
            assert neo4j["env_vars_configured"]["NEO4J_URI"] is True

    def test_dimensions_list_all_backends(self):
        result = get_all_storage_info(
            vector_storage="NanoVectorDBStorage",
            graph_storage="NetworkXStorage",
            kv_storage="JsonKVStorage",
            doc_status_storage="JsonDocStatusStorage",
        )
        assert len(result["vector"]["backends"]) == 8
        assert len(result["graph"]["backends"]) == 5
        assert len(result["kv"]["backends"]) == 4
        assert len(result["doc_status"]["backends"]) == 4


# ── Config Tests ────────────────────────────────────────────────


class TestStorageConfig:
    def test_defaults(self, tmp_path):
        s = Settings(
            working_dir=str(tmp_path / "w"),
            upload_dir=str(tmp_path / "u"),
            parser_output_dir=str(tmp_path / "p"),
            llm_api_key="k",
        )
        assert s.vector_storage == "NanoVectorDBStorage"
        assert s.graph_storage == "NetworkXStorage"
        assert s.kv_storage == "JsonKVStorage"
        assert s.doc_status_storage == "JsonDocStatusStorage"

    def test_env_override_graph(self, tmp_path):
        with patch.dict(os.environ, {"GRAPH_STORAGE": "Neo4JStorage"}):
            s = Settings(
                working_dir=str(tmp_path / "w"),
                upload_dir=str(tmp_path / "u"),
                parser_output_dir=str(tmp_path / "p"),
                llm_api_key="k",
            )
            assert s.graph_storage == "Neo4JStorage"

    def test_env_override_kv(self, tmp_path):
        with patch.dict(os.environ, {"KV_STORAGE": "PGKVStorage"}):
            s = Settings(
                working_dir=str(tmp_path / "w"),
                upload_dir=str(tmp_path / "u"),
                parser_output_dir=str(tmp_path / "p"),
                llm_api_key="k",
            )
            assert s.kv_storage == "PGKVStorage"

    def test_env_override_doc_status(self, tmp_path):
        with patch.dict(os.environ, {"DOC_STATUS_STORAGE": "RedisDocStatusStorage"}):
            s = Settings(
                working_dir=str(tmp_path / "w"),
                upload_dir=str(tmp_path / "u"),
                parser_output_dir=str(tmp_path / "p"),
                llm_api_key="k",
            )
            assert s.doc_status_storage == "RedisDocStatusStorage"


# ── Endpoint Tests ──────────────────────────────────────────────


class TestStorageBackendsEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/api/v1/config/storage-backends")
        assert resp.status_code == 200

    def test_has_all_four_dimensions(self, client):
        data = client.get("/api/v1/config/storage-backends").json()
        assert "vector" in data
        assert "graph" in data
        assert "kv" in data
        assert "doc_status" in data

    def test_has_scaling_flags(self, client):
        data = client.get("/api/v1/config/storage-backends").json()
        assert "all_remote" in data
        assert "scaling_ready" in data

    def test_default_config_not_scaling_ready(self, client):
        data = client.get("/api/v1/config/storage-backends").json()
        # Default backends are file-based
        assert data["scaling_ready"] is False

    def test_each_dimension_has_backends_list(self, client):
        data = client.get("/api/v1/config/storage-backends").json()
        for dim in ("vector", "graph", "kv", "doc_status"):
            assert "active" in data[dim]
            assert "is_local" in data[dim]
            assert "backends" in data[dim]
            assert len(data[dim]["backends"]) > 0

    def test_backend_item_has_expected_fields(self, client):
        data = client.get("/api/v1/config/storage-backends").json()
        backend = data["vector"]["backends"][0]
        assert "name" in backend
        assert "class_name" in backend
        assert "is_local" in backend
        assert "is_active" in backend
        assert "required_env_vars" in backend
        assert "env_vars_configured" in backend
        assert "description" in backend
