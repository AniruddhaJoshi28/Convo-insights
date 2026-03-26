"""Tests for Knowledgebase CRUD and KB-scoped document/query endpoints."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from inforag.db.engine import Database

# MockKBManager, kb_client, mock_kb_manager, test_settings, sample_pdf_bytes
# are all provided by conftest.py


# ---------------------------------------------------------------------------
# Fixtures unique to this module
# ---------------------------------------------------------------------------


@pytest.fixture
async def created_kb(mock_kb_manager):
    """Create a KB in the mock manager and return it."""
    kb = await mock_kb_manager.create_kb("Test KB", "A test knowledgebase")
    return kb


@pytest.fixture
def db_kb_client(test_settings):
    """TestClient with MockKBManager backed by an in-memory SQLite database."""
    import inforag.config as cfg
    import inforag.dependencies as deps
    from inforag.main import create_app
    from tests.conftest import MockKBManager

    db = Database()
    loop = asyncio.new_event_loop()
    loop.run_until_complete(db.connect("sqlite+aiosqlite:///:memory:"))
    loop.run_until_complete(db.create_tables())

    mgr = MockKBManager(test_settings, database=db)

    original_settings = cfg.settings
    original_service = deps._rag_service
    original_kb = deps._kb_manager

    cfg.settings = test_settings
    deps._rag_service = MagicMock()
    deps._rag_service._initialized = True
    deps._rag_service.rag = MagicMock()
    deps._rag_service.is_ready = True
    deps._kb_manager = mgr

    with patch.object(deps, "settings", test_settings):
        app = create_app()
        client = TestClient(app, raise_server_exceptions=False)
        yield client

    loop.run_until_complete(db.disconnect())
    loop.close()
    cfg.settings = original_settings
    deps._rag_service = original_service
    deps._kb_manager = original_kb


# ---------------------------------------------------------------------------
# KB CRUD Tests
# ---------------------------------------------------------------------------


class TestKBCreate:
    def test_create_kb_returns_201(self, kb_client):
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "My KB", "description": "Test knowledge base"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "My KB"
        assert data["description"] == "Test knowledge base"
        assert data["id"].startswith("kb-")
        assert data["status"] == "active"
        assert data["document_count"] == 0

    def test_create_kb_without_description(self, kb_client):
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "Minimal KB"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "Minimal KB"
        assert data["description"] == ""

    def test_create_kb_empty_name_returns_422(self, kb_client):
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": ""},
        )
        assert resp.status_code == 422

    def test_create_duplicate_name_returns_409(self, kb_client):
        kb_client.post("/api/v1/knowledgebases", json={"name": "Unique"})
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Unique"})
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "KNOWLEDGEBASE_ALREADY_EXISTS"

    def test_create_duplicate_name_case_insensitive(self, kb_client):
        kb_client.post("/api/v1/knowledgebases", json={"name": "CaseSensitive"})
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "casesensitive"})
        assert resp.status_code == 409


class TestKBList:
    def test_list_empty_returns_200(self, kb_client):
        resp = kb_client.get("/api/v1/knowledgebases")
        assert resp.status_code == 200
        data = resp.json()
        assert data["knowledgebases"] == []
        assert data["pagination"]["total_count"] == 0

    def test_list_with_kbs(self, kb_client):
        kb_client.post("/api/v1/knowledgebases", json={"name": "KB 1"})
        kb_client.post("/api/v1/knowledgebases", json={"name": "KB 2"})
        resp = kb_client.get("/api/v1/knowledgebases")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["knowledgebases"]) == 2
        assert data["pagination"]["total_count"] == 2

    def test_list_pagination(self, kb_client):
        for i in range(5):
            kb_client.post("/api/v1/knowledgebases", json={"name": f"KB {i}"})
        resp = kb_client.get("/api/v1/knowledgebases?page=1&page_size=2")
        data = resp.json()
        assert len(data["knowledgebases"]) == 2
        assert data["pagination"]["total_count"] == 5
        assert data["pagination"]["has_next"] is True

    def test_list_pagination_last_page(self, kb_client):
        for i in range(3):
            kb_client.post("/api/v1/knowledgebases", json={"name": f"KB {i}"})
        resp = kb_client.get("/api/v1/knowledgebases?page=2&page_size=2")
        data = resp.json()
        assert len(data["knowledgebases"]) == 1
        assert data["pagination"]["has_next"] is False
        assert data["pagination"]["has_prev"] is True


class TestKBGet:
    def test_get_existing_kb(self, kb_client):
        create_resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "Details KB", "description": "With details"},
        )
        kb_id = create_resp.json()["id"]

        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == kb_id
        assert data["name"] == "Details KB"
        assert data["description"] == "With details"

    def test_get_nonexistent_returns_404(self, kb_client):
        resp = kb_client.get("/api/v1/knowledgebases/kb-nonexistent")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "KNOWLEDGEBASE_NOT_FOUND"


class TestKBUpdate:
    def test_update_name(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Old Name"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}",
            json={"name": "New Name"},
        )
        assert resp.status_code == 200
        assert resp.json()["name"] == "New Name"

    def test_update_description(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Desc KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}",
            json={"description": "Updated description"},
        )
        assert resp.status_code == 200
        assert resp.json()["description"] == "Updated description"

    def test_update_both(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Both KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}",
            json={"name": "Updated Both", "description": "New desc"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "Updated Both"
        assert data["description"] == "New desc"

    def test_update_nonexistent_returns_404(self, kb_client):
        resp = kb_client.patch(
            "/api/v1/knowledgebases/kb-nonexistent",
            json={"name": "Nope"},
        )
        assert resp.status_code == 404

    def test_update_name_to_duplicate_returns_409(self, kb_client):
        kb_client.post("/api/v1/knowledgebases", json={"name": "First"})
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Second"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}",
            json={"name": "First"},
        )
        assert resp.status_code == 409


class TestKBDelete:
    def test_delete_returns_200(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Delete Me"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.delete(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"

        # Verify it's gone
        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.status_code == 404

    def test_delete_nonexistent_returns_404(self, kb_client):
        resp = kb_client.delete("/api/v1/knowledgebases/kb-nonexistent")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# KB-scoped Document Tests
# ---------------------------------------------------------------------------


class TestKBDocumentUpload:
    def test_upload_to_kb_returns_201(self, kb_client, sample_pdf_bytes):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Doc KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("report.pdf", sample_pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["id"].startswith("doc-")
        assert data["filename"] == "report.pdf"
        assert data["status"] == "uploaded"

    def test_upload_to_nonexistent_kb_returns_404(self, kb_client, sample_pdf_bytes):
        resp = kb_client.post(
            "/api/v1/knowledgebases/kb-nonexistent/documents",
            files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 404

    def test_upload_unsupported_type_returns_400(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Upload KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("malware.exe", b"bad", "application/octet-stream")},
        )
        assert resp.status_code == 400

    def test_upload_writes_to_kb_dir(self, kb_client, sample_pdf_bytes, test_settings):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Dir KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("check.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = resp.json()["id"]

        # File should be in kb_storage_dir/kb_id/uploads/doc_id/
        kb_upload_dir = Path(test_settings.kb_storage_dir) / kb_id / "uploads" / doc_id
        assert kb_upload_dir.exists()
        files = list(kb_upload_dir.iterdir())
        assert len(files) == 1
        assert files[0].name == "check.pdf"


class TestKBDocumentList:
    def test_list_empty_kb_documents(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Empty Docs KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert data["documents"] == []

    def test_list_documents_after_upload(self, kb_client, sample_pdf_bytes):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "List KB"})
        kb_id = create_resp.json()["id"]

        kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("doc1.pdf", sample_pdf_bytes, "application/pdf")},
        )
        kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("doc2.pdf", sample_pdf_bytes, "application/pdf")},
        )

        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["documents"]) == 2

    def test_list_documents_nonexistent_kb_returns_404(self, kb_client):
        resp = kb_client.get("/api/v1/knowledgebases/kb-nonexistent/documents")
        assert resp.status_code == 404


class TestKBDocumentGet:
    def test_get_uploaded_document(self, kb_client, sample_pdf_bytes):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Get Doc KB"})
        kb_id = create_resp.json()["id"]

        upload_resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("detail.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["id"]

        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["doc_id"] == doc_id
        assert data["status"] == "uploaded"

    def test_get_nonexistent_doc_returns_404(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "No Doc KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents/doc-nonexistent")
        assert resp.status_code == 404


class TestKBDocumentProcess:
    def test_process_returns_202(self, kb_client, mock_kb_manager, sample_pdf_bytes):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Process KB"})
        kb_id = create_resp.json()["id"]

        upload_resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("proc.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["id"]

        # Mock _ensure_rag_initialized so start_processing doesn't need real RAG
        mock_kb_manager._ensure_rag_initialized = AsyncMock()
        kb = mock_kb_manager.get_kb(kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.process_document_complete = AsyncMock()

        resp = kb_client.post(f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}/process")
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "processing"

    def test_process_nonexistent_doc_returns_404(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Proc404 KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.post(f"/api/v1/knowledgebases/{kb_id}/documents/doc-fake/process")
        assert resp.status_code == 404


class TestKBDocumentDelete:
    def test_delete_document(self, kb_client, sample_pdf_bytes):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "DelDoc KB"})
        kb_id = create_resp.json()["id"]

        upload_resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("del.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["id"]

        resp = kb_client.delete(f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}")
        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"


class TestKBTextInsert:
    def test_insert_text_returns_201(self, kb_client, mock_kb_manager):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Text KB"})
        kb_id = create_resp.json()["id"]

        # Mock _ensure_rag_initialized and the lightrag insert
        kb = mock_kb_manager.get_kb(kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.lightrag.ainsert = AsyncMock()

        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents/text",
            json={"text": "Hello, knowledgebase!", "source": "test"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["id"].startswith("doc-")
        assert data["content_length"] == 21
        assert data["source"] == "test"


# ---------------------------------------------------------------------------
# KB-scoped Query Tests
# ---------------------------------------------------------------------------


class TestKBQuery:
    @pytest.fixture(autouse=True)
    def setup_kb_with_rag(self, kb_client, mock_kb_manager):
        """Create a KB and mock its RAG instance for querying."""
        self.create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Query KB"})
        self.kb_id = self.create_resp.json()["id"]

        kb = mock_kb_manager.get_kb(self.kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.aquery = AsyncMock(return_value="Mocked KB answer.")
        kb.rag.aquery_with_multimodal = AsyncMock(return_value="Multimodal KB answer.")

    def test_query_returns_200(self, kb_client):
        resp = kb_client.post(
            f"/api/v1/knowledgebases/{self.kb_id}/query",
            json={"query": "What is this about?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "Mocked KB answer."
        assert data["knowledgebase_id"] == self.kb_id

    def test_query_with_mode(self, kb_client):
        resp = kb_client.post(
            f"/api/v1/knowledgebases/{self.kb_id}/query",
            json={"query": "Test", "mode": "local"},
        )
        assert resp.status_code == 200
        assert resp.json()["mode"] == "local"

    def test_query_nonexistent_kb_returns_404(self, kb_client):
        resp = kb_client.post(
            "/api/v1/knowledgebases/kb-nonexistent/query",
            json={"query": "Test"},
        )
        assert resp.status_code == 404

    def test_query_empty_string_returns_422(self, kb_client):
        resp = kb_client.post(
            f"/api/v1/knowledgebases/{self.kb_id}/query",
            json={"query": ""},
        )
        assert resp.status_code == 422


class TestKBQueryStream:
    def test_stream_returns_ndjson(self, kb_client, mock_kb_manager):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Stream KB"})
        kb_id = create_resp.json()["id"]

        kb = mock_kb_manager.get_kb(kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()

        async def mock_stream(*args, **kwargs):
            for chunk in ["Hello", " ", "world"]:
                yield chunk

        kb.rag.lightrag.aquery = AsyncMock(return_value=mock_stream())

        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/query/stream",
            json={"query": "Stream test"},
        )
        assert resp.status_code == 200
        assert "application/x-ndjson" in resp.headers.get("content-type", "")


class TestKBQueryContext:
    def test_context_query_returns_200(self, kb_client, mock_kb_manager):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Context KB"})
        kb_id = create_resp.json()["id"]

        kb = mock_kb_manager.get_kb(kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.lightrag.aquery = AsyncMock(return_value="Retrieved context here.")

        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/query/context",
            json={"query": "Context test"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["context"] == "Retrieved context here."
        assert data["knowledgebase_id"] == kb_id


class TestKBQueryMultimodal:
    def test_multimodal_query_returns_200(self, kb_client, mock_kb_manager):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "MM KB"})
        kb_id = create_resp.json()["id"]

        kb = mock_kb_manager.get_kb(kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.aquery_with_multimodal = AsyncMock(return_value="Multimodal response.")

        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/query/multimodal",
            json={
                "query": "Describe the image",
                "multimodal_content": [{"type": "image", "img_path": "/tmp/test.png"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "Multimodal response."
        assert data["knowledgebase_id"] == kb_id


# ---------------------------------------------------------------------------
# KB Isolation Tests
# ---------------------------------------------------------------------------


class TestKBIsolation:
    def test_document_in_kb_a_not_visible_in_kb_b(self, kb_client, sample_pdf_bytes):
        """Documents uploaded to KB-A should not appear when listing KB-B docs."""
        resp_a = kb_client.post("/api/v1/knowledgebases", json={"name": "KB Alpha"})
        kb_a_id = resp_a.json()["id"]

        resp_b = kb_client.post("/api/v1/knowledgebases", json={"name": "KB Beta"})
        kb_b_id = resp_b.json()["id"]

        # Upload to KB-A
        kb_client.post(
            f"/api/v1/knowledgebases/{kb_a_id}/documents",
            files={"file": ("alpha.pdf", sample_pdf_bytes, "application/pdf")},
        )

        # KB-B should have no docs
        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_b_id}/documents")
        assert resp.status_code == 200
        assert len(resp.json()["documents"]) == 0

        # KB-A should have 1 doc
        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_a_id}/documents")
        assert resp.status_code == 200
        assert len(resp.json()["documents"]) == 1

    def test_delete_kb_removes_its_data(self, kb_client, sample_pdf_bytes, test_settings):
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Ephemeral KB"})
        kb_id = resp.json()["id"]

        kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("ephemeral.pdf", sample_pdf_bytes, "application/pdf")},
        )

        # KB dir should exist
        kb_dir = Path(test_settings.kb_storage_dir) / kb_id
        assert kb_dir.exists()

        # Delete KB
        kb_client.delete(f"/api/v1/knowledgebases/{kb_id}")

        # KB dir should be gone
        assert not kb_dir.exists()

    def test_kb_document_count_reflects_uploads(self, kb_client, sample_pdf_bytes):
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Count KB"})
        kb_id = resp.json()["id"]

        # Initially 0 docs
        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.json()["document_count"] == 0

        # Upload 2 docs
        kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("a.pdf", sample_pdf_bytes, "application/pdf")},
        )
        kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("b.pdf", sample_pdf_bytes, "application/pdf")},
        )

        # Should show 2 docs
        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.json()["document_count"] == 2


# ---------------------------------------------------------------------------
# Document Management UI Backend Tests
# ---------------------------------------------------------------------------


class TestKBDocumentSearch:
    def test_search_by_filename(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "Search KB"})
        kb_id = resp.json()["id"]

        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("report_2024.pdf", sample_pdf_bytes, "application/pdf")},
        )
        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("notes.txt", sample_pdf_bytes, "text/plain")},
        )

        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents?search=report")
        assert resp.status_code == 200
        docs = resp.json()["documents"]
        assert len(docs) == 1
        assert "report" in docs[0]["filename"].lower()

    def test_search_no_match(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "SearchEmpty KB"})
        kb_id = resp.json()["id"]

        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("data.pdf", sample_pdf_bytes, "application/pdf")},
        )

        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents?search=nonexistent")
        assert resp.status_code == 200
        assert resp.json()["pagination"]["total_count"] == 0


class TestKBDocumentSort:
    def test_sort_by_filename_asc(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "Sort KB"})
        kb_id = resp.json()["id"]

        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("zebra.pdf", sample_pdf_bytes, "application/pdf")},
        )
        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("alpha.pdf", sample_pdf_bytes, "application/pdf")},
        )

        resp = db_kb_client.get(
            f"/api/v1/knowledgebases/{kb_id}/documents?sort_by=filename&sort_order=asc"
        )
        assert resp.status_code == 200
        docs = resp.json()["documents"]
        assert docs[0]["filename"] == "alpha.pdf"
        assert docs[1]["filename"] == "zebra.pdf"

    def test_sort_default_is_created_at_desc(self, db_kb_client, sample_pdf_bytes):
        import time

        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "SortDef KB"})
        kb_id = resp.json()["id"]

        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("first.pdf", sample_pdf_bytes, "application/pdf")},
        )
        time.sleep(0.05)  # Ensure distinct created_at timestamps
        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("second.pdf", sample_pdf_bytes, "application/pdf")},
        )

        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents")
        assert resp.status_code == 200
        docs = resp.json()["documents"]
        # Default sort is created_at desc, so second uploaded appears first
        assert docs[0]["filename"] == "second.pdf"


class TestKBDocumentUpdate:
    def test_disable_document(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "Update KB"})
        kb_id = resp.json()["id"]

        upload_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["id"]

        resp = db_kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}",
            json={"enabled": False},
        )
        assert resp.status_code == 200
        assert resp.json()["enabled"] is False

    def test_update_chunking_mode(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "ChunkUpd KB"})
        kb_id = resp.json()["id"]

        upload_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["id"]

        resp = db_kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}",
            json={"chunking_mode": "semantic"},
        )
        assert resp.status_code == 200
        assert resp.json()["chunking_mode"] == "semantic"

    def test_update_nonexistent_doc_returns_404(self, db_kb_client):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "Upd404 KB"})
        kb_id = resp.json()["id"]

        resp = db_kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}/documents/doc-nonexistent",
            json={"enabled": False},
        )
        assert resp.status_code == 404


class TestKBDocumentBulk:
    def test_bulk_disable(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "Bulk KB"})
        kb_id = resp.json()["id"]

        doc_ids = []
        for name in ["a.pdf", "b.pdf", "c.pdf"]:
            r = db_kb_client.post(
                f"/api/v1/knowledgebases/{kb_id}/documents",
                files={"file": (name, sample_pdf_bytes, "application/pdf")},
            )
            doc_ids.append(r.json()["id"])

        resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents/bulk",
            json={"document_ids": doc_ids[:2], "action": "disable"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == "disable"
        assert data["affected_count"] == 2

    def test_bulk_enable(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "BulkEn KB"})
        kb_id = resp.json()["id"]

        r = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = r.json()["id"]

        # Disable first
        db_kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}",
            json={"enabled": False},
        )

        # Bulk enable
        resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents/bulk",
            json={"document_ids": [doc_id], "action": "enable"},
        )
        assert resp.status_code == 200
        assert resp.json()["affected_count"] == 1

    def test_bulk_invalid_action_returns_400(self, db_kb_client):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "BulkErr KB"})
        kb_id = resp.json()["id"]

        resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents/bulk",
            json={"document_ids": ["doc-1"], "action": "invalid"},
        )
        assert resp.status_code == 400


class TestKBStats:
    def test_stats_endpoint(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "Stats KB"})
        kb_id = resp.json()["id"]

        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("a.pdf", sample_pdf_bytes, "application/pdf")},
        )
        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("b.pdf", sample_pdf_bytes, "application/pdf")},
        )

        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_documents"] == 2
        assert "status_counts" in data
        assert "enabled_count" in data

    def test_stats_nonexistent_kb_returns_404(self, db_kb_client):
        resp = db_kb_client.get("/api/v1/knowledgebases/kb-nonexistent/stats")
        assert resp.status_code == 404


class TestKBDocumentEnabledFilter:
    def test_filter_by_enabled(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "EnabledFilt KB"})
        kb_id = resp.json()["id"]

        # Upload 2 docs
        r1 = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("a.pdf", sample_pdf_bytes, "application/pdf")},
        )
        r2 = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("b.pdf", sample_pdf_bytes, "application/pdf")},
        )

        # Disable the second
        doc_id_2 = r2.json()["id"]
        db_kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id_2}",
            json={"enabled": False},
        )

        # Filter enabled=true
        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents?enabled=true")
        assert resp.status_code == 200
        assert resp.json()["pagination"]["total_count"] == 1

        # Filter enabled=false
        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}/documents?enabled=false")
        assert resp.status_code == 200
        assert resp.json()["pagination"]["total_count"] == 1


# ---------------------------------------------------------------------------
# Metadata Field CRUD Tests
# ---------------------------------------------------------------------------


class TestMetadataFieldCRUD:

    def test_create_metadata_field(self, db_kb_client):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "MetaFieldKB"})
        kb_id = resp.json()["id"]

        resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "author", "field_type": "string"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "author"
        assert data["field_type"] == "string"
        assert "id" in data

    def test_list_metadata_fields(self, db_kb_client):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "ListFieldsKB"})
        kb_id = resp.json()["id"]

        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "author", "field_type": "string"},
        )
        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "year", "field_type": "number"},
        )

        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}/metadata")
        assert resp.status_code == 200
        fields = resp.json()["fields"]
        assert len(fields) == 2

    def test_update_metadata_field(self, db_kb_client):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "UpdateFieldKB"})
        kb_id = resp.json()["id"]

        create_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "old_name", "field_type": "string"},
        )
        field_id = create_resp.json()["id"]

        resp = db_kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}/metadata/{field_id}",
            json={"name": "new_name"},
        )
        assert resp.status_code == 200
        assert resp.json()["name"] == "new_name"

    def test_delete_metadata_field(self, db_kb_client):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "DelFieldKB"})
        kb_id = resp.json()["id"]

        create_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "temp", "field_type": "string"},
        )
        field_id = create_resp.json()["id"]

        resp = db_kb_client.delete(f"/api/v1/knowledgebases/{kb_id}/metadata/{field_id}")
        assert resp.status_code == 200

        # Verify it's gone
        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}/metadata")
        assert len(resp.json()["fields"]) == 0

    def test_duplicate_field_name_returns_409(self, db_kb_client):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "DupFieldKB"})
        kb_id = resp.json()["id"]

        db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "author", "field_type": "string"},
        )
        resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "author", "field_type": "string"},
        )
        assert resp.status_code == 409


# ---------------------------------------------------------------------------
# Document Metadata Assignment Tests
# ---------------------------------------------------------------------------


class TestDocumentMetadata:

    def test_set_and_get_document_metadata(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "DocMetaKB"})
        kb_id = resp.json()["id"]

        # Create a metadata field
        field_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "author", "field_type": "string"},
        )
        field_id = field_resp.json()["id"]

        # Upload a document
        doc_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = doc_resp.json()["id"]

        # Set metadata
        resp = db_kb_client.put(
            f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}/metadata",
            json={"metadata": [{"field_id": field_id, "value": "John Doe"}]},
        )
        assert resp.status_code == 200
        assert resp.json()["fields_set"] == 1

        # Get metadata
        resp = db_kb_client.get(
            f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}/metadata"
        )
        assert resp.status_code == 200
        meta = resp.json()["metadata"]
        assert len(meta) == 1
        assert meta[0]["field_name"] == "author"
        assert meta[0]["value"] == "John Doe"

    def test_batch_set_metadata(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "BatchMetaKB"})
        kb_id = resp.json()["id"]

        # Create field
        field_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "dept", "field_type": "string"},
        )
        field_id = field_resp.json()["id"]

        # Upload 2 documents
        doc_ids = []
        for name in ["a.pdf", "b.pdf"]:
            r = db_kb_client.post(
                f"/api/v1/knowledgebases/{kb_id}/documents",
                files={"file": (name, sample_pdf_bytes, "application/pdf")},
            )
            doc_ids.append(r.json()["id"])

        # Batch set
        resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents/metadata",
            json={
                "document_ids": doc_ids,
                "metadata": [{"field_id": field_id, "value": "Engineering"}],
            },
        )
        assert resp.status_code == 200
        assert resp.json()["affected_documents"] == 2

    def test_metadata_on_nonexistent_doc_returns_404(self, db_kb_client):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "NoDocMetaKB"})
        kb_id = resp.json()["id"]

        resp = db_kb_client.get(
            f"/api/v1/knowledgebases/{kb_id}/documents/doc-nonexistent/metadata"
        )
        assert resp.status_code == 404

    def test_number_metadata(self, db_kb_client, sample_pdf_bytes):
        resp = db_kb_client.post("/api/v1/knowledgebases", json={"name": "NumMetaKB"})
        kb_id = resp.json()["id"]

        # Create number field
        field_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/metadata",
            json={"name": "score", "field_type": "number"},
        )
        field_id = field_resp.json()["id"]

        # Upload doc
        doc_resp = db_kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = doc_resp.json()["id"]

        # Set number metadata
        db_kb_client.put(
            f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}/metadata",
            json={"metadata": [{"field_id": field_id, "value": 95.5}]},
        )

        # Get and verify
        resp = db_kb_client.get(
            f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}/metadata"
        )
        meta = resp.json()["metadata"]
        assert meta[0]["value"] == 95.5
        assert meta[0]["field_type"] == "number"


# ---------------------------------------------------------------------------
# KB Query with Metadata Filters
# ---------------------------------------------------------------------------


class TestKBQueryWithMetadataFilters:
    @pytest.fixture(autouse=True)
    def setup_kb_with_rag(self, kb_client, mock_kb_manager):
        self.create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Filter Query KB"})
        self.kb_id = self.create_resp.json()["id"]

        kb = mock_kb_manager.get_kb(self.kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.aquery = AsyncMock(return_value="Mocked KB answer.")

    def test_query_without_filters_returns_200(self, kb_client):
        resp = kb_client.post(
            f"/api/v1/knowledgebases/{self.kb_id}/query",
            json={"query": "test"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "Mocked KB answer."

    def test_query_with_empty_filters_returns_200(self, kb_client):
        resp = kb_client.post(
            f"/api/v1/knowledgebases/{self.kb_id}/query",
            json={"query": "test", "metadata_filters": []},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "Mocked KB answer."

    def test_query_with_filters_no_db_returns_no_match(self, kb_client):
        """When no DB is configured, metadata filter returns empty → no match message."""
        resp = kb_client.post(
            f"/api/v1/knowledgebases/{self.kb_id}/query",
            json={
                "query": "test",
                "metadata_filters": [{"field_id": "mf-123", "operator": "eq", "value": "engineering"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        # No DB means filter_documents_by_metadata returns [], meaning no matches
        assert "No documents match" in data["response"]
        assert data["metadata"]["matching_documents"] == 0

    def test_query_response_includes_filter_metadata(self, kb_client):
        resp = kb_client.post(
            f"/api/v1/knowledgebases/{self.kb_id}/query",
            json={
                "query": "test",
                "metadata_filters": [{"field_id": "mf-123", "operator": "eq", "value": "x"}],
            },
        )
        data = resp.json()
        assert "metadata" in data
        assert data["metadata"]["metadata_filters_applied"] == 1


# ── UUID-based ID Generation ───────────────────────────────────


class TestUUIDBasedIdGeneration:
    """Verify UUID-based ID generation is multi-pod safe."""

    def test_kb_id_has_correct_prefix(self, kb_client):
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "ID Test KB", "description": "test"},
        )
        assert resp.status_code == 201
        assert resp.json()["id"].startswith("kb-")

    def test_kb_id_length_is_consistent(self, kb_client):
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "ID Length KB", "description": "test"},
        )
        kb_id = resp.json()["id"]
        # "kb-" + 12 hex chars = 15
        assert len(kb_id) == 15

    def test_two_kbs_get_different_ids(self, kb_client):
        resp1 = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "KB One", "description": "test"},
        )
        resp2 = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "KB Two", "description": "test"},
        )
        assert resp1.json()["id"] != resp2.json()["id"]

    def test_doc_id_has_correct_prefix(self, kb_client):
        # Create KB first
        kb_resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "Doc ID KB"},
        )
        kb_id = kb_resp.json()["id"]
        # Upload document
        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("test.txt", b"hello world", "text/plain")},
        )
        assert resp.status_code == 201
        assert resp.json()["id"].startswith("doc-")


# ---------------------------------------------------------------------------
# KB Document Retry Tests
# ---------------------------------------------------------------------------


class TestKBDocumentRetry:
    def test_retry_returns_202(self, kb_client, mock_kb_manager, sample_pdf_bytes):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Retry KB"})
        kb_id = create_resp.json()["id"]

        upload_resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/documents",
            files={"file": ("retry.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = upload_resp.json()["id"]

        # Retry checks file existence and calls start_processing (no-op in mock)
        resp = kb_client.post(f"/api/v1/knowledgebases/{kb_id}/documents/{doc_id}/retry")
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "processing"

    def test_retry_nonexistent_doc_returns_404(self, kb_client):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Retry404 KB"})
        kb_id = create_resp.json()["id"]

        resp = kb_client.post(f"/api/v1/knowledgebases/{kb_id}/documents/doc-fake/retry")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# KB VLM Query Tests
# ---------------------------------------------------------------------------


class TestKBVLMQuery:
    def test_vlm_query_returns_200(self, kb_client, mock_kb_manager):
        create_resp = kb_client.post("/api/v1/knowledgebases", json={"name": "VLM KB"})
        kb_id = create_resp.json()["id"]

        kb = mock_kb_manager.get_kb(kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.aquery_vlm_enhanced = AsyncMock(return_value="VLM KB answer.")

        resp = kb_client.post(
            f"/api/v1/knowledgebases/{kb_id}/query/vlm",
            json={"query": "Describe the chart"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "VLM KB answer."
        assert data["knowledgebase_id"] == kb_id

    def test_vlm_query_nonexistent_kb_returns_404(self, kb_client):
        resp = kb_client.post(
            "/api/v1/knowledgebases/kb-nonexistent/query/vlm",
            json={"query": "Test"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Per-KB Model Configuration Tests
# ---------------------------------------------------------------------------


class TestKBModelConfig:
    """Test per-KB LLM and embedding model configuration."""

    def test_create_kb_no_model_overrides_returns_nulls(self, kb_client):
        """Default KB has null model overrides (uses global defaults)."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "default-models"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["llm_model"] is None
        assert data["llm_api_base"] is None
        assert data["embedding_model"] is None
        assert data["embedding_api_base"] is None
        assert data["embedding_dimensions"] is None
        assert data["embedding_max_tokens"] is None

    def test_create_kb_with_llm_override(self, kb_client):
        """Create KB with custom LLM model."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={
                "name": "custom-llm",
                "llm_model": "gpt-4o",
                "llm_api_base": "https://custom.openai.com/v1",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["llm_model"] == "gpt-4o"
        assert data["llm_api_base"] == "https://custom.openai.com/v1"

    def test_create_kb_with_embedding_override(self, kb_client):
        """Create KB with custom embedding model."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={
                "name": "custom-embedding",
                "embedding_model": "text-embedding-3-large",
                "embedding_dimensions": 3072,
                "embedding_max_tokens": 8191,
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["embedding_model"] == "text-embedding-3-large"
        assert data["embedding_dimensions"] == 3072
        assert data["embedding_max_tokens"] == 8191

    def test_create_kb_with_all_model_overrides(self, kb_client):
        """Create KB with both LLM and embedding overrides."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={
                "name": "full-custom",
                "llm_model": "claude-sonnet-4-20250514",
                "llm_api_base": "https://api.anthropic.com/v1",
                "embedding_model": "text-embedding-3-large",
                "embedding_api_base": "https://custom-embed.com/v1",
                "embedding_dimensions": 3072,
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["llm_model"] == "claude-sonnet-4-20250514"
        assert data["llm_api_base"] == "https://api.anthropic.com/v1"
        assert data["embedding_model"] == "text-embedding-3-large"
        assert data["embedding_api_base"] == "https://custom-embed.com/v1"
        assert data["embedding_dimensions"] == 3072

    def test_api_keys_not_in_response(self, kb_client):
        """API keys should not appear in responses."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={
                "name": "secret-keys",
                "llm_api_key": "sk-secret-llm-key",
                "embedding_api_key": "sk-secret-embed-key",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        # API keys are not returned in the response
        assert "llm_api_key" not in data
        assert "embedding_api_key" not in data

    def test_get_kb_shows_model_config(self, kb_client):
        """GET detail endpoint returns model config."""
        create_resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={
                "name": "model-detail",
                "llm_model": "gpt-4o",
                "embedding_model": "text-embedding-3-large",
            },
        )
        kb_id = create_resp.json()["id"]
        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["llm_model"] == "gpt-4o"
        assert data["embedding_model"] == "text-embedding-3-large"

    def test_list_kbs_shows_model_config(self, kb_client):
        """List endpoint includes model config."""
        kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "model-list-test", "llm_model": "gpt-4o"},
        )
        resp = kb_client.get("/api/v1/knowledgebases")
        assert resp.status_code == 200
        kbs = resp.json()["knowledgebases"]
        matching = [kb for kb in kbs if kb["name"] == "model-list-test"]
        assert len(matching) == 1
        assert matching[0]["llm_model"] == "gpt-4o"

    def test_update_kb_model_config(self, kb_client):
        """PATCH endpoint can update model config."""
        create_resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "update-model"},
        )
        kb_id = create_resp.json()["id"]
        assert create_resp.json()["llm_model"] is None

        resp = kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}",
            json={"llm_model": "gpt-4o", "embedding_model": "text-embedding-3-large"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["llm_model"] == "gpt-4o"
        assert data["embedding_model"] == "text-embedding-3-large"

    def test_invalid_embedding_dimensions_returns_422(self, kb_client):
        """embedding_dimensions must be >= 1."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "bad-dims", "embedding_dimensions": 0},
        )
        assert resp.status_code == 422


class TestKBModelConfigDB:
    """Test per-KB model config persistence with real DB."""

    def test_model_config_persisted_in_db(self, db_kb_client):
        """Model config should survive create → get round-trip with DB."""
        create_resp = db_kb_client.post(
            "/api/v1/knowledgebases",
            json={
                "name": "db-model-test",
                "llm_model": "gpt-4o",
                "llm_api_base": "https://custom.api.com/v1",
                "embedding_model": "text-embedding-3-large",
                "embedding_dimensions": 3072,
                "embedding_max_tokens": 8191,
            },
        )
        assert create_resp.status_code == 201
        kb_id = create_resp.json()["id"]

        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["llm_model"] == "gpt-4o"
        assert data["llm_api_base"] == "https://custom.api.com/v1"
        assert data["embedding_model"] == "text-embedding-3-large"
        assert data["embedding_dimensions"] == 3072
        assert data["embedding_max_tokens"] == 8191

    def test_model_config_update_persisted(self, db_kb_client):
        """Model config updates should persist in DB."""
        create_resp = db_kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "db-model-update"},
        )
        kb_id = create_resp.json()["id"]

        db_kb_client.patch(
            f"/api/v1/knowledgebases/{kb_id}",
            json={"llm_model": "claude-sonnet-4-20250514"},
        )

        resp = db_kb_client.get(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.json()["llm_model"] == "claude-sonnet-4-20250514"
