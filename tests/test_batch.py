"""Tests for batch upload and processing endpoints."""

import asyncio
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
def batch_client(mock_kb_manager, test_settings):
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


@pytest.fixture
def sample_pdf_bytes():
    return b"%PDF-1.4 fake pdf content for testing"


@pytest.fixture
def sample_docx_bytes():
    return b"PK\x03\x04 fake docx content"


def _create_kb(client, name="Batch KB"):
    """Helper to create a KB and return its ID."""
    resp = client.post("/api/v1/knowledgebases", json={"name": name})
    assert resp.status_code == 201
    return resp.json()["id"]


# ---------------------------------------------------------------------------
# Tests — Batch Upload
# ---------------------------------------------------------------------------


class TestBatchUpload:
    def test_batch_upload_multiple_files_returns_201(self, batch_client, sample_pdf_bytes):
        kb_id = _create_kb(batch_client)
        resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("report1.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("report2.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("report3.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["batch_id"].startswith("batch-")
        assert data["kb_id"] == kb_id
        assert data["total_documents"] == 3
        assert len(data["uploaded"]) == 3
        assert len(data["failed"]) == 0
        assert data["status"] == "uploaded"

    def test_batch_upload_single_file(self, batch_client, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "Single Batch KB")
        resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[("files", ("one.pdf", sample_pdf_bytes, "application/pdf"))],
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["total_documents"] == 1
        assert data["uploaded"][0]["filename"] == "one.pdf"

    def test_batch_upload_with_unsupported_file(self, batch_client, sample_pdf_bytes):
        """One valid + one unsupported file: valid succeeds, unsupported fails."""
        kb_id = _create_kb(batch_client, "Mixed Batch KB")
        resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("good.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("bad.exe", b"malware", "application/octet-stream")),
            ],
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["total_documents"] == 1  # only the successful upload
        assert len(data["uploaded"]) == 1
        assert data["uploaded"][0]["filename"] == "good.pdf"
        assert len(data["failed"]) == 1
        assert data["failed"][0]["filename"] == "bad.exe"

    def test_batch_upload_to_nonexistent_kb_returns_404(self, batch_client, sample_pdf_bytes):
        resp = batch_client.post(
            "/api/v1/knowledgebases/kb-nonexistent/batches",
            files=[("files", ("test.pdf", sample_pdf_bytes, "application/pdf"))],
        )
        assert resp.status_code == 404

    def test_batch_upload_writes_files_to_kb_dir(self, batch_client, sample_pdf_bytes, test_settings):
        kb_id = _create_kb(batch_client, "Dir Batch KB")
        resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("a.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("b.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )
        data = resp.json()
        for doc in data["uploaded"]:
            doc_dir = Path(test_settings.kb_storage_dir) / kb_id / "uploads" / doc["doc_id"]
            assert doc_dir.exists()
            files = list(doc_dir.iterdir())
            assert len(files) == 1

    def test_batch_upload_doc_ids_are_unique(self, batch_client, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "Unique ID KB")
        resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("x.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("y.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )
        data = resp.json()
        doc_ids = [d["doc_id"] for d in data["uploaded"]]
        assert len(set(doc_ids)) == 2  # all unique


# ---------------------------------------------------------------------------
# Tests — Batch Status
# ---------------------------------------------------------------------------


class TestBatchStatus:
    def test_get_batch_status_after_upload(self, batch_client, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "Status KB")
        upload_resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("doc1.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("doc2.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )
        batch_id = upload_resp.json()["batch_id"]

        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_id}/batches/{batch_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["batch_id"] == batch_id
        assert data["kb_id"] == kb_id
        assert data["total"] == 2
        assert data["status"] == "uploaded"
        assert data["uploaded"] == 2
        assert data["processing"] == 0
        assert data["completed"] == 0
        assert data["failed"] == 0
        assert data["progress_percent"] == 0.0
        assert len(data["documents"]) == 2

    def test_get_nonexistent_batch_returns_404(self, batch_client):
        kb_id = _create_kb(batch_client, "No Batch KB")
        resp = batch_client.get(
            f"/api/v1/knowledgebases/{kb_id}/batches/batch-nonexistent"
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "BATCH_NOT_FOUND"

    def test_batch_status_shows_progress(self, batch_client, mock_kb_manager, sample_pdf_bytes):
        """Simulate some docs completed, some processing — check aggregate."""
        kb_id = _create_kb(batch_client, "Progress KB")
        upload_resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("a.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("b.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("c.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("d.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )
        batch_id = upload_resp.json()["batch_id"]
        doc_ids = [d["doc_id"] for d in upload_resp.json()["uploaded"]]

        # Mock get_document_status for each doc
        kb = mock_kb_manager.get_kb(kb_id)

        statuses = {
            doc_ids[0]: {"doc_id": doc_ids[0], "status": "processed"},  # completed
            doc_ids[1]: {"doc_id": doc_ids[1], "status": "processed"},  # completed
            doc_ids[2]: {"doc_id": doc_ids[2], "status": "processing"},  # in progress
            doc_ids[3]: {"doc_id": doc_ids[3], "status": "uploaded"},  # not started
        }
        original_get_status = mock_kb_manager.get_document_status

        async def mock_get_status(kb_inst, doc_id):
            if doc_id in statuses:
                return statuses[doc_id]
            return await original_get_status(kb_inst, doc_id)

        mock_kb_manager.get_document_status = mock_get_status

        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_id}/batches/{batch_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 4
        assert data["completed"] == 2
        assert data["processing"] == 1
        assert data["uploaded"] == 1
        assert data["progress_percent"] == 50.0
        assert data["status"] == "processing"

    def test_batch_status_all_completed(self, batch_client, mock_kb_manager, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "Done KB")
        upload_resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("x.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("y.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )
        batch_id = upload_resp.json()["batch_id"]
        doc_ids = [d["doc_id"] for d in upload_resp.json()["uploaded"]]

        async def mock_get_status(kb_inst, doc_id):
            return {"doc_id": doc_id, "status": "processed"}

        mock_kb_manager.get_document_status = mock_get_status

        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_id}/batches/{batch_id}")
        data = resp.json()
        assert data["status"] == "completed"
        assert data["completed"] == 2
        assert data["progress_percent"] == 100.0

    def test_batch_status_partial_failure(self, batch_client, mock_kb_manager, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "Partial Fail KB")
        upload_resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("ok.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("fail.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )
        batch_id = upload_resp.json()["batch_id"]
        doc_ids = [d["doc_id"] for d in upload_resp.json()["uploaded"]]

        statuses = {
            doc_ids[0]: {"doc_id": doc_ids[0], "status": "processed"},
            doc_ids[1]: {"doc_id": doc_ids[1], "status": "failed", "error_message": "Parse error"},
        }

        async def mock_get_status(kb_inst, doc_id):
            return statuses.get(doc_id, {"doc_id": doc_id, "status": "uploaded"})

        mock_kb_manager.get_document_status = mock_get_status

        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_id}/batches/{batch_id}")
        data = resp.json()
        assert data["status"] == "partial_failure"
        assert data["completed"] == 1
        assert data["failed"] == 1


# ---------------------------------------------------------------------------
# Tests — Batch Process
# ---------------------------------------------------------------------------


class TestBatchProcess:
    def test_process_batch_returns_202(self, batch_client, mock_kb_manager, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "Process Batch KB")
        upload_resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("p1.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("p2.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )
        batch_id = upload_resp.json()["batch_id"]

        # Mock RAG so processing doesn't fail
        mock_kb_manager._ensure_rag_initialized = AsyncMock()
        kb = mock_kb_manager.get_kb(kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.process_document_complete = AsyncMock()

        resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches/{batch_id}/process"
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["batch_id"] == batch_id
        assert data["status"] == "processing"
        assert data["total_documents"] == 2

    def test_process_nonexistent_batch_returns_404(self, batch_client):
        kb_id = _create_kb(batch_client, "No Process KB")
        resp = batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches/batch-fake/process"
        )
        assert resp.status_code == 404

    def test_process_batch_nonexistent_kb_returns_404(self, batch_client):
        resp = batch_client.post(
            "/api/v1/knowledgebases/kb-nonexistent/batches/batch-fake/process"
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Tests — Batch List
# ---------------------------------------------------------------------------


class TestBatchList:
    def test_list_empty_batches(self, batch_client):
        kb_id = _create_kb(batch_client, "Empty Batches KB")
        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_id}/batches")
        assert resp.status_code == 200
        data = resp.json()
        assert data["batches"] == []
        assert data["pagination"]["total_count"] == 0

    def test_list_batches_after_upload(self, batch_client, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "List Batches KB")
        # Create 2 batches
        batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[("files", ("a.pdf", sample_pdf_bytes, "application/pdf"))],
        )
        batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[("files", ("b.pdf", sample_pdf_bytes, "application/pdf"))],
        )

        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_id}/batches")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["batches"]) == 2
        assert data["pagination"]["total_count"] == 2

    def test_list_batches_pagination(self, batch_client, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "Paginated Batches KB")
        for i in range(5):
            batch_client.post(
                f"/api/v1/knowledgebases/{kb_id}/batches",
                files=[("files", (f"doc{i}.pdf", sample_pdf_bytes, "application/pdf"))],
            )

        resp = batch_client.get(
            f"/api/v1/knowledgebases/{kb_id}/batches?page=1&page_size=2"
        )
        data = resp.json()
        assert len(data["batches"]) == 2
        assert data["pagination"]["total_count"] == 5
        assert data["pagination"]["has_next"] is True

    def test_list_batches_nonexistent_kb_returns_404(self, batch_client):
        resp = batch_client.get("/api/v1/knowledgebases/kb-nonexistent/batches")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Tests — Batch Isolation
# ---------------------------------------------------------------------------


class TestBatchFileLimit:
    def test_batch_exceeding_limit_returns_400(self, batch_client, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "Limit KB")
        with patch("inforag.routers.v1.batch.settings") as mock_settings:
            mock_settings.max_batch_files = 3
            resp = batch_client.post(
                f"/api/v1/knowledgebases/{kb_id}/batches",
                files=[
                    ("files", (f"doc{i}.pdf", sample_pdf_bytes, "application/pdf"))
                    for i in range(4)
                ],
            )
            assert resp.status_code == 400
            assert resp.json()["error"]["code"] == "BATCH_TOO_LARGE"

    def test_batch_at_limit_returns_201(self, batch_client, sample_pdf_bytes):
        kb_id = _create_kb(batch_client, "AtLimit KB")
        with patch("inforag.routers.v1.batch.settings") as mock_settings:
            mock_settings.max_batch_files = 3
            mock_settings.max_upload_size_mb = 10
            resp = batch_client.post(
                f"/api/v1/knowledgebases/{kb_id}/batches",
                files=[
                    ("files", (f"doc{i}.pdf", sample_pdf_bytes, "application/pdf"))
                    for i in range(3)
                ],
            )
            assert resp.status_code == 201
            assert resp.json()["total_documents"] == 3


class TestBatchIsolation:
    def test_batch_in_kb_a_not_visible_in_kb_b(self, batch_client, sample_pdf_bytes):
        """Batches from one KB should not appear in another KB."""
        kb_a_id = _create_kb(batch_client, "Batch KB A")
        kb_b_id = _create_kb(batch_client, "Batch KB B")

        # Upload batch to KB-A
        batch_client.post(
            f"/api/v1/knowledgebases/{kb_a_id}/batches",
            files=[("files", ("a.pdf", sample_pdf_bytes, "application/pdf"))],
        )

        # KB-B should have no batches
        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_b_id}/batches")
        assert len(resp.json()["batches"]) == 0

        # KB-A should have 1 batch
        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_a_id}/batches")
        assert len(resp.json()["batches"]) == 1

    def test_batch_documents_appear_in_kb_document_list(self, batch_client, sample_pdf_bytes):
        """Documents from batch upload should also be visible in the KB's document list."""
        kb_id = _create_kb(batch_client, "Cross List KB")
        batch_client.post(
            f"/api/v1/knowledgebases/{kb_id}/batches",
            files=[
                ("files", ("r1.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("r2.pdf", sample_pdf_bytes, "application/pdf")),
            ],
        )

        resp = batch_client.get(f"/api/v1/knowledgebases/{kb_id}/documents")
        assert resp.status_code == 200
        assert len(resp.json()["documents"]) == 2
