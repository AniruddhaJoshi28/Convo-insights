"""Tests for multi-knowledgebase query endpoint."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from inforag.config import Settings
from tests.conftest import MockKBManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_dirs(tmp_path):
    dirs = {
        "working_dir": str(tmp_path / "rag_storage"),
        "upload_dir": str(tmp_path / "uploads"),
        "parser_output_dir": str(tmp_path / "parser_output"),
        "kb_storage_dir": str(tmp_path / "knowledgebases"),
    }
    for d in dirs.values():
        Path(d).mkdir(parents=True, exist_ok=True)
    return dirs


@pytest.fixture
def test_settings(tmp_dirs):
    return Settings(
        working_dir=tmp_dirs["working_dir"],
        upload_dir=tmp_dirs["upload_dir"],
        parser_output_dir=tmp_dirs["parser_output_dir"],
        kb_storage_dir=tmp_dirs["kb_storage_dir"],
        parser="text",
        api_key="",
        llm_api_key="test-key",
        llm_model="test-model",
    )


@pytest.fixture
def mock_kb_manager(test_settings):
    return MockKBManager(test_settings)


@pytest.fixture
def multi_client(mock_kb_manager, test_settings):
    """TestClient with mocked KB manager."""
    import inforag.config as cfg
    import inforag.dependencies as deps
    from inforag.main import create_app

    original_settings = cfg.settings
    original_service = deps._rag_service
    original_kb = deps._kb_manager

    cfg.settings = test_settings
    deps._rag_service = MagicMock()
    deps._rag_service._initialized = True
    deps._rag_service.rag = MagicMock()
    deps._rag_service.is_ready = True
    deps._kb_manager = mock_kb_manager

    with patch.object(deps, "settings", test_settings):
        app = create_app()
        client = TestClient(app, raise_server_exceptions=False)
        yield client

    cfg.settings = original_settings
    deps._rag_service = original_service
    deps._kb_manager = original_kb


def _setup_kb_with_rag(mgr, kb_id, answer="Mocked answer."):
    """Set up a KB's RAG mock for querying."""
    kb = mgr.get_kb(kb_id)
    kb._initialized = True
    kb.rag = MagicMock()
    kb.rag.lightrag = MagicMock()
    kb.rag.aquery = AsyncMock(return_value=answer)
    return kb


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMultiKBQuery:
    def test_query_two_kbs_returns_merged(self, multi_client, mock_kb_manager):
        """Query 2 KBs, verify fan-out + merged response."""
        # Create 2 KBs
        r1 = multi_client.post("/api/v1/knowledgebases", json={"name": "Finance"})
        r2 = multi_client.post("/api/v1/knowledgebases", json={"name": "Sales"})
        kb1_id = r1.json()["id"]
        kb2_id = r2.json()["id"]

        _setup_kb_with_rag(mock_kb_manager, kb1_id, "Revenue was $10M.")
        _setup_kb_with_rag(mock_kb_manager, kb2_id, "Sales grew 20%.")

        # Mock the LLM merge call
        mock_kb_manager._create_llm_func = MagicMock(
            return_value=AsyncMock(return_value="Revenue was $10M and sales grew 20%.")
        )

        resp = multi_client.post(
            "/api/v1/knowledgebases/query",
            json={"query": "What are the trends?", "kb_ids": [kb1_id, kb2_id]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["knowledgebases_queried"] == 2
        assert len(data["kb_results"]) == 2
        assert data["kb_results"][0]["kb_name"] == "Finance"
        assert data["kb_results"][1]["kb_name"] == "Sales"
        assert data["response"] == "Revenue was $10M and sales grew 20%."

    def test_single_kb_no_merge(self, multi_client, mock_kb_manager):
        """Single KB in list should return its answer directly without merge."""
        r = multi_client.post("/api/v1/knowledgebases", json={"name": "Solo"})
        kb_id = r.json()["id"]
        _setup_kb_with_rag(mock_kb_manager, kb_id, "Direct answer.")

        resp = multi_client.post(
            "/api/v1/knowledgebases/query",
            json={"query": "Test?", "kb_ids": [kb_id]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["knowledgebases_queried"] == 1
        assert data["response"] == "Direct answer."
        assert len(data["kb_results"]) == 1

    def test_nonexistent_kb_returns_404(self, multi_client):
        """A nonexistent KB ID in the list should return 404."""
        resp = multi_client.post(
            "/api/v1/knowledgebases/query",
            json={"query": "Test?", "kb_ids": ["kb-nonexistent"]},
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "KNOWLEDGEBASE_NOT_FOUND"

    def test_empty_kb_ids_returns_422(self, multi_client):
        """Empty kb_ids list should be rejected by validation."""
        resp = multi_client.post(
            "/api/v1/knowledgebases/query",
            json={"query": "Test?", "kb_ids": []},
        )
        assert resp.status_code == 422

    def test_empty_query_returns_422(self, multi_client):
        resp = multi_client.post(
            "/api/v1/knowledgebases/query",
            json={"query": "", "kb_ids": ["kb-whatever"]},
        )
        assert resp.status_code == 422

    def test_custom_merge_prompt(self, multi_client, mock_kb_manager):
        """Custom merge_prompt should be passed to the LLM call."""
        r1 = multi_client.post("/api/v1/knowledgebases", json={"name": "A"})
        r2 = multi_client.post("/api/v1/knowledgebases", json={"name": "B"})
        kb1_id = r1.json()["id"]
        kb2_id = r2.json()["id"]

        _setup_kb_with_rag(mock_kb_manager, kb1_id, "Answer A")
        _setup_kb_with_rag(mock_kb_manager, kb2_id, "Answer B")

        captured_system_prompt = []
        original_llm = AsyncMock(return_value="Custom merged.")

        async def capturing_llm(prompt, system_prompt=None, **kwargs):
            captured_system_prompt.append(system_prompt)
            return await original_llm(prompt, system_prompt=system_prompt, **kwargs)

        mock_kb_manager._create_llm_func = MagicMock(return_value=capturing_llm)

        resp = multi_client.post(
            "/api/v1/knowledgebases/query",
            json={
                "query": "Test?",
                "kb_ids": [kb1_id, kb2_id],
                "merge_prompt": "Be very concise.",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["response"] == "Custom merged."
        assert captured_system_prompt[0] == "Be very concise."

    def test_individual_kb_results_included(self, multi_client, mock_kb_manager):
        """Response should include individual per-KB answers."""
        r1 = multi_client.post("/api/v1/knowledgebases", json={"name": "HR"})
        r2 = multi_client.post("/api/v1/knowledgebases", json={"name": "Legal"})
        kb1_id = r1.json()["id"]
        kb2_id = r2.json()["id"]

        _setup_kb_with_rag(mock_kb_manager, kb1_id, "HR says yes.")
        _setup_kb_with_rag(mock_kb_manager, kb2_id, "Legal says maybe.")

        mock_kb_manager._create_llm_func = MagicMock(
            return_value=AsyncMock(return_value="Merged.")
        )

        resp = multi_client.post(
            "/api/v1/knowledgebases/query",
            json={"query": "Policy?", "kb_ids": [kb1_id, kb2_id]},
        )
        data = resp.json()
        results_by_name = {r["kb_name"]: r["response"] for r in data["kb_results"]}
        assert results_by_name["HR"] == "HR says yes."
        assert results_by_name["Legal"] == "Legal says maybe."

    def test_mode_passed_through(self, multi_client, mock_kb_manager):
        """Query mode should be passed to each KB query."""
        r = multi_client.post("/api/v1/knowledgebases", json={"name": "ModeTest"})
        kb_id = r.json()["id"]
        _setup_kb_with_rag(mock_kb_manager, kb_id, "Local answer.")

        resp = multi_client.post(
            "/api/v1/knowledgebases/query",
            json={"query": "Test?", "kb_ids": [kb_id], "mode": "local"},
        )
        assert resp.status_code == 200
        assert resp.json()["mode"] == "local"
