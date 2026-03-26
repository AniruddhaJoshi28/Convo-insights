"""Tests for vector backend registry, config, and discovery endpoint."""

import os
from unittest.mock import patch

from inforag.config import Settings
from inforag.vector_backends import (
    VECTOR_BACKENDS,
    VectorBackendInfo,
    current_backend_supports_native_filter,
    get_backend_info,
)


# ── Registry Tests ──────────────────────────────────────────────


class TestVectorBackendRegistry:
    def test_all_six_backends_registered(self):
        assert len(VECTOR_BACKENDS) == 6
        expected = {
            "NanoVectorDBStorage",
            "FaissVectorDBStorage",
            "PGVectorStorage",
            "MilvusVectorDBStorage",
            "QdrantVectorDBStorage",
            "MongoVectorDBStorage",
        }
        assert set(VECTOR_BACKENDS.keys()) == expected

    def test_each_entry_is_vector_backend_info(self):
        for info in VECTOR_BACKENDS.values():
            assert isinstance(info, VectorBackendInfo)
            assert info.name
            assert info.class_name

    def test_get_backend_info_known(self):
        info = get_backend_info("QdrantVectorDBStorage")
        assert info is not None
        assert info.name == "Qdrant"

    def test_get_backend_info_unknown_returns_none(self):
        assert get_backend_info("NonExistentStorage") is None

    def test_native_filter_flags(self):
        # Backends WITHOUT native filtering
        assert current_backend_supports_native_filter("NanoVectorDBStorage") is False
        assert current_backend_supports_native_filter("FaissVectorDBStorage") is False
        # Backends WITH native filtering
        assert current_backend_supports_native_filter("PGVectorStorage") is True
        assert current_backend_supports_native_filter("MilvusVectorDBStorage") is True
        assert current_backend_supports_native_filter("QdrantVectorDBStorage") is True
        assert current_backend_supports_native_filter("MongoVectorDBStorage") is True

    def test_native_filter_unknown_returns_false(self):
        assert current_backend_supports_native_filter("UnknownStorage") is False

    def test_qdrant_requires_env_vars(self):
        info = get_backend_info("QdrantVectorDBStorage")
        assert "QDRANT_URL" in info.required_env_vars

    def test_nano_requires_no_env_vars(self):
        info = get_backend_info("NanoVectorDBStorage")
        assert info.required_env_vars == []


# ── Config Tests ────────────────────────────────────────────────


class TestVectorStorageConfig:
    def test_default_is_nano(self, tmp_path):
        s = Settings(
            working_dir=str(tmp_path / "w"),
            upload_dir=str(tmp_path / "u"),
            parser_output_dir=str(tmp_path / "p"),
            llm_api_key="k",
        )
        assert s.vector_storage == "NanoVectorDBStorage"

    def test_env_override(self, tmp_path):
        with patch.dict(os.environ, {"VECTOR_STORAGE": "QdrantVectorDBStorage"}):
            s = Settings(
                working_dir=str(tmp_path / "w"),
                upload_dir=str(tmp_path / "u"),
                parser_output_dir=str(tmp_path / "p"),
                llm_api_key="k",
            )
            assert s.vector_storage == "QdrantVectorDBStorage"


# ── Discovery Endpoint Tests ────────────────────────────────────


class TestVectorBackendsEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/api/v1/config/vector-backends")
        assert resp.status_code == 200

    def test_lists_all_six_backends(self, client):
        resp = client.get("/api/v1/config/vector-backends")
        data = resp.json()
        assert len(data["backends"]) == 6

    def test_shows_current_active(self, client):
        resp = client.get("/api/v1/config/vector-backends")
        data = resp.json()
        assert data["current_backend"] == "NanoVectorDBStorage"
        active = [b for b in data["backends"] if b["active"]]
        assert len(active) == 1
        assert active[0]["class_name"] == "NanoVectorDBStorage"

    def test_backend_has_expected_fields(self, client):
        resp = client.get("/api/v1/config/vector-backends")
        backend = resp.json()["backends"][0]
        assert "name" in backend
        assert "class_name" in backend
        assert "active" in backend
        assert "supports_native_metadata_filter" in backend
        assert "required_env_vars" in backend
        assert "env_vars_configured" in backend
        assert "description" in backend
