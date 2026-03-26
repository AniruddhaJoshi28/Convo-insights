"""Tests for API key authentication and request ID middleware."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from tests.conftest import MockKBManager, MockRAGService


@pytest.fixture
def auth_kb_client(test_settings_with_auth):
    """TestClient with API key auth enabled and KB manager."""
    import inforag.config as cfg
    import inforag.dependencies as deps
    from inforag.main import create_app

    original_settings = cfg.settings
    original_service = deps._rag_service
    original_kb = deps._kb_manager

    cfg.settings = test_settings_with_auth
    deps._rag_service = MockRAGService(test_settings_with_auth)
    deps._kb_manager = MockKBManager(test_settings_with_auth)

    with patch.object(deps, "settings", test_settings_with_auth):
        app = create_app()
        client = TestClient(app, raise_server_exceptions=False)
        yield client

    cfg.settings = original_settings
    deps._rag_service = original_service
    deps._kb_manager = original_kb


class TestApiKeyAuth:
    def test_no_auth_required_when_key_not_configured(self, client):
        """When api_key is empty, all requests pass without auth."""
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200

    def test_valid_api_key_passes(self, auth_kb_client):
        resp = auth_kb_client.get(
            "/api/v1/health",
            headers={"X-API-Key": "test-secret-key-123"},
        )
        assert resp.status_code == 200

    def test_invalid_api_key_returns_401(self, auth_kb_client):
        resp = auth_kb_client.get(
            "/api/v1/knowledgebases",
            headers={"X-API-Key": "wrong-key"},
        )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"

    def test_missing_api_key_returns_401(self, auth_kb_client):
        resp = auth_kb_client.get("/api/v1/knowledgebases")
        assert resp.status_code == 401

    def test_auth_on_kb_create(self, auth_kb_client):
        resp = auth_kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "Auth Test KB"},
        )
        assert resp.status_code == 401

        resp = auth_kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "Auth Test KB"},
            headers={"X-API-Key": "test-secret-key-123"},
        )
        assert resp.status_code == 201

    def test_auth_on_kb_document_upload(self, auth_kb_client):
        # Create KB first
        resp = auth_kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "Upload Auth KB"},
            headers={"X-API-Key": "test-secret-key-123"},
        )
        kb_id = resp.json()["id"]

        # Upload without auth fails
        resp = auth_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("test.pdf", b"fake", "application/pdf")},
        )
        assert resp.status_code == 401

        # Upload with auth succeeds
        resp = auth_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("test.pdf", b"fake", "application/pdf")},
            headers={"X-API-Key": "test-secret-key-123"},
        )
        assert resp.status_code == 201

    def test_auth_on_kb_list(self, auth_kb_client):
        resp = auth_kb_client.get("/api/v1/knowledgebases")
        assert resp.status_code == 401


class TestRequestId:
    def test_response_has_request_id_header(self, client):
        resp = client.get("/api/v1/health")
        assert "X-Request-Id" in resp.headers
        assert len(resp.headers["X-Request-Id"]) > 0

    def test_custom_request_id_preserved(self, client):
        custom_id = "my-trace-id-12345"
        resp = client.get("/api/v1/health", headers={"X-Request-Id": custom_id})
        assert resp.headers["X-Request-Id"] == custom_id

    def test_request_id_generated_when_missing(self, client):
        resp1 = client.get("/api/v1/health")
        resp2 = client.get("/api/v1/health")
        assert resp1.headers["X-Request-Id"] != resp2.headers["X-Request-Id"]
