"""Integration tests for batch upload and processing.

Two test tiers:

1. **Management tests** — BatchTestKBManager with no-op start_processing.
   Validates DB persistence, listing, status aggregation, KB isolation.

2. **Real ingestion tests** — Real KnowledgebaseManager with mocked LLM/embedding.
   Uploads .txt files → processes them through real RAG pipeline → verifies
   documents reach "ready" status in DB. No Docling/PaddleOCR needed (.txt
   files take the fast path via ainsert).
"""

import pytest

from inforag.db.engine import Database
from inforag.db.repositories import BatchRepository, DocumentRepository
from inforag.services.kb_manager import KnowledgebaseManager

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class BatchTestKBManager(KnowledgebaseManager):
    """KBManager with no-op start_processing for batch management tests."""

    async def initialize(self):
        pass  # No disk scanning

    def start_processing(self, kb, doc_id: str, file_path: str, parse_method: str = "auto") -> None:
        """No-op — avoids asyncio.create_task() which doesn't work in tests."""
        pass


# ---------------------------------------------------------------------------
# Fixtures — management tests (no-op processing)
# ---------------------------------------------------------------------------


@pytest.fixture
async def batch_db(integration_settings):
    """Real SQLite database for batch tests."""
    db = Database()
    await db.connect(integration_settings.database_url)
    await db.create_tables()
    yield db
    await db.disconnect()


@pytest.fixture
async def batch_mgr(integration_settings, batch_db):
    """KBManager with real DB, no-op processing."""
    integration_settings.ensure_directories()
    mgr = BatchTestKBManager(integration_settings, database=batch_db)
    await mgr.initialize()
    yield mgr
    await mgr.shutdown()


@pytest.fixture
async def batch_kb(batch_mgr):
    """Pre-created KB for batch management tests."""
    kb = await batch_mgr.create_kb(name="Batch Test KB", description="For batch integration tests")
    return kb


# ---------------------------------------------------------------------------
# Fixtures — real ingestion tests (mocked LLM/embedding, real RAG pipeline)
# ---------------------------------------------------------------------------


@pytest.fixture
async def ingestion_mgr(integration_settings, batch_db, mock_llm_and_embedding):
    """Real KnowledgebaseManager with real DB and mocked LLM/embedding."""
    integration_settings.ensure_directories()
    mgr = KnowledgebaseManager(integration_settings, database=batch_db)
    await mgr.initialize()
    yield mgr
    await mgr.shutdown()


@pytest.fixture
async def ingestion_kb(ingestion_mgr):
    """Pre-created KB for real ingestion tests."""
    kb = await ingestion_mgr.create_kb(
        name="Ingestion Test KB", description="For batch ingestion integration tests"
    )
    return kb


# ---------------------------------------------------------------------------
# Management Tests — batch upload, list, status, process routing
# ---------------------------------------------------------------------------


class TestBatchUpload:
    """Test batch upload creates batch + documents in DB correctly."""

    async def test_batch_upload_creates_batch_and_docs(self, batch_mgr, batch_kb):
        files = [
            ("doc1.txt", b"Hello world document one"),
            ("doc2.txt", b"Second document content"),
            ("doc3.txt", b"Third document for batch"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)

        assert result["batch_id"].startswith("batch-")
        assert result["kb_id"] == batch_kb.kb_id
        assert len(result["documents"]) == 3
        assert len(result["failed_uploads"]) == 0

        for doc in result["documents"]:
            assert doc["doc_id"].startswith("doc-")
            assert doc["status"] == "uploaded"
            assert doc["size_bytes"] > 0

    async def test_batch_upload_unsupported_file_records_failure(self, batch_mgr, batch_kb):
        files = [
            ("good.txt", b"Valid text file"),
            ("bad.xyz", b"Unsupported file type"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)

        assert len(result["documents"]) == 1
        assert len(result["failed_uploads"]) == 1
        assert result["failed_uploads"][0]["filename"] == "bad.xyz"

    async def test_batch_persisted_in_db(self, batch_mgr, batch_kb):
        files = [("test.txt", b"Test content")]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        # Verify batch exists in DB
        batch = await batch_mgr.get_batch_async(batch_kb, batch_id)
        assert batch["batch_id"] == batch_id
        assert len(batch["documents"]) == 1

    async def test_documents_linked_to_batch_in_db(self, batch_mgr, batch_kb, batch_db):
        files = [
            ("a.txt", b"File A"),
            ("b.txt", b"File B"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        # Verify documents are linked via batch_id in DB
        async with batch_db.get_session() as session:
            doc_repo = DocumentRepository(session)
            docs = await doc_repo.list_by_batch(batch_id)
            assert len(docs) == 2
            filenames = {d.filename for d in docs}
            assert filenames == {"a.txt", "b.txt"}


class TestBatchList:
    """Test batch listing returns correct data from DB."""

    async def test_list_batches_returns_all(self, batch_mgr, batch_kb):
        # Create two batches
        await batch_mgr.create_batch_upload(batch_kb, [("a.txt", b"A")])
        await batch_mgr.create_batch_upload(batch_kb, [("b.txt", b"B")])

        batches = await batch_mgr.list_batches(batch_kb)
        assert len(batches) == 2

    async def test_list_batches_includes_documents(self, batch_mgr, batch_kb):
        """Key bug regression: list_batches from DB must include documents."""
        files = [
            ("x.txt", b"File X"),
            ("y.txt", b"File Y"),
            ("z.txt", b"File Z"),
        ]
        await batch_mgr.create_batch_upload(batch_kb, files)

        batches = await batch_mgr.list_batches(batch_kb)
        assert len(batches) == 1

        batch = batches[0]
        assert "documents" in batch, "DB path must include 'documents' key"
        assert len(batch["documents"]) == 3

    async def test_list_batches_kb_isolation(self, batch_mgr):
        """Batches from different KBs are isolated."""
        kb1 = await batch_mgr.create_kb(name="KB1")
        kb2 = await batch_mgr.create_kb(name="KB2")

        await batch_mgr.create_batch_upload(kb1, [("a.txt", b"A")])
        await batch_mgr.create_batch_upload(kb1, [("b.txt", b"B")])
        await batch_mgr.create_batch_upload(kb2, [("c.txt", b"C")])

        batches_kb1 = await batch_mgr.list_batches(kb1)
        batches_kb2 = await batch_mgr.list_batches(kb2)
        assert len(batches_kb1) == 2
        assert len(batches_kb2) == 1


class TestBatchStatus:
    """Test batch status aggregation."""

    async def test_initial_status_all_uploaded(self, batch_mgr, batch_kb):
        files = [("a.txt", b"A"), ("b.txt", b"B")]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        status = await batch_mgr.get_batch_status(batch_kb, batch_id)
        assert status["status"] == "uploaded"
        assert status["total"] == 2
        assert status["uploaded"] == 2
        assert status["completed"] == 0
        assert status["processing"] == 0
        assert status["failed"] == 0
        assert status["progress_percent"] == 0.0

    async def test_status_documents_list(self, batch_mgr, batch_kb):
        files = [("a.txt", b"A")]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        status = await batch_mgr.get_batch_status(batch_kb, batch_id)
        assert len(status["documents"]) == 1
        assert status["documents"][0]["filename"] == "a.txt"


class TestBatchProcess:
    """Test batch processing flow (no-op start_processing)."""

    async def test_process_batch_starts_all_docs(self, batch_mgr, batch_kb):
        files = [
            ("a.txt", b"Content A"),
            ("b.txt", b"Content B"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        # Process should not raise
        processed = await batch_mgr.process_batch(batch_kb, batch_id)
        assert len(processed["documents"]) == 2

    async def test_process_batch_not_found_raises(self, batch_mgr, batch_kb):
        from inforag.exceptions import BatchNotFoundError

        with pytest.raises(BatchNotFoundError):
            await batch_mgr.process_batch(batch_kb, "batch-nonexistent")


class TestBatchEndToEnd:
    """End-to-end batch management flow (no-op processing)."""

    async def test_full_batch_lifecycle(self, batch_mgr, batch_kb):
        # 1. Upload batch
        files = [
            ("report.txt", b"This is a test report about AI."),
            ("notes.txt", b"Meeting notes from the sprint review."),
            ("summary.txt", b"Executive summary of Q4 results."),
        ]
        upload_result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = upload_result["batch_id"]
        assert len(upload_result["documents"]) == 3

        # 2. List batches — should include this batch with documents
        batches = await batch_mgr.list_batches(batch_kb)
        assert len(batches) >= 1
        our_batch = next(b for b in batches if b["batch_id"] == batch_id)
        assert "documents" in our_batch
        assert len(our_batch["documents"]) == 3

        # 3. Check status before processing
        status_before = await batch_mgr.get_batch_status(batch_kb, batch_id)
        assert status_before["total"] == 3
        assert status_before["uploaded"] == 3
        assert status_before["completed"] == 0

        # 4. Process batch
        processed = await batch_mgr.process_batch(batch_kb, batch_id)
        assert len(processed["documents"]) == 3

        # 5. Check status after processing (start_processing is no-op,
        #    so docs stay "uploaded" in DB — but the flow shouldn't error)
        status_after = await batch_mgr.get_batch_status(batch_kb, batch_id)
        assert status_after["total"] == 3

    async def test_batch_with_mixed_valid_invalid_files(self, batch_mgr, batch_kb):
        """Upload with mix of valid and invalid files."""
        files = [
            ("good1.txt", b"Valid document one"),
            ("good2.md", b"# Valid markdown"),
            ("bad.exe", b"Invalid executable"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)

        assert len(result["documents"]) == 2
        assert len(result["failed_uploads"]) == 1
        assert result["failed_uploads"][0]["filename"] == "bad.exe"

        # Batch still processable with good docs
        batch_id = result["batch_id"]
        processed = await batch_mgr.process_batch(batch_kb, batch_id)
        assert len(processed["documents"]) == 2


# ---------------------------------------------------------------------------
# Real Ingestion Tests — actual RAG pipeline with mocked LLM/embedding
# ---------------------------------------------------------------------------


class TestBatchRealIngestion:
    """Batch ingestion through real RAG pipeline.

    Uses .txt files (fast path: direct ainsert, no parser/Docling needed).
    LLM and embedding are mocked at the LightRAG boundary.
    Verifies documents actually reach "ready" status in DB after processing.
    """

    async def test_single_doc_batch_ingestion(self, ingestion_mgr, ingestion_kb):
        """Upload and process a single .txt file through real RAG."""
        files = [("hello.txt", b"Hello world. This is a test document for RAG ingestion.")]
        result = await ingestion_mgr.create_batch_upload(ingestion_kb, files)
        batch_id = result["batch_id"]
        doc_id = result["documents"][0]["doc_id"]
        file_path = result["documents"][0]["filename"]

        # Get the actual file path from the upload dir
        doc_dir = ingestion_kb.upload_dir / doc_id
        actual_path = str(doc_dir / file_path)

        # Process document directly (not via start_processing/create_task)
        await ingestion_mgr.process_document(ingestion_kb, doc_id, actual_path)

        # Verify document status is "ready" in DB
        status = await ingestion_mgr.get_document_status(ingestion_kb, doc_id)
        assert status["status"] == "ready", f"Expected 'ready', got '{status['status']}'"

    async def test_multi_doc_batch_ingestion(self, ingestion_mgr, ingestion_kb):
        """Upload and process multiple .txt files through real RAG."""
        files = [
            ("doc_alpha.txt", b"Alpha document about machine learning and neural networks."),
            ("doc_beta.txt", b"Beta document covering natural language processing techniques."),
            ("doc_gamma.txt", b"Gamma document discussing computer vision and image recognition."),
        ]
        result = await ingestion_mgr.create_batch_upload(ingestion_kb, files)
        batch_id = result["batch_id"]

        # Process each document through real RAG
        for doc in result["documents"]:
            doc_id = doc["doc_id"]
            doc_dir = ingestion_kb.upload_dir / doc_id
            actual_path = str(doc_dir / doc["filename"])
            await ingestion_mgr.process_document(ingestion_kb, doc_id, actual_path)

        # Verify all documents reached "ready" status
        for doc in result["documents"]:
            status = await ingestion_mgr.get_document_status(ingestion_kb, doc["doc_id"])
            assert status["status"] == "ready", (
                f"Doc {doc['doc_id']} ({doc['filename']}): "
                f"expected 'ready', got '{status['status']}'"
            )

        # Verify batch status shows all completed
        batch_status = await ingestion_mgr.get_batch_status(ingestion_kb, batch_id)
        assert batch_status["total"] == 3
        assert batch_status["completed"] == 3
        assert batch_status["progress_percent"] == 100.0
        assert batch_status["status"] == "completed"

    async def test_batch_ingestion_status_transitions(self, ingestion_mgr, ingestion_kb):
        """Verify status transitions: uploaded → processing → ready."""
        files = [("transition.txt", b"Document for testing status transitions.")]
        result = await ingestion_mgr.create_batch_upload(ingestion_kb, files)
        batch_id = result["batch_id"]
        doc_id = result["documents"][0]["doc_id"]

        # Before processing: status should be "uploaded"
        status_before = await ingestion_mgr.get_document_status(ingestion_kb, doc_id)
        assert status_before["status"] == "uploaded"

        # Process the document
        doc_dir = ingestion_kb.upload_dir / doc_id
        actual_path = str(doc_dir / result["documents"][0]["filename"])
        await ingestion_mgr.process_document(ingestion_kb, doc_id, actual_path)

        # After processing: status should be "ready"
        status_after = await ingestion_mgr.get_document_status(ingestion_kb, doc_id)
        assert status_after["status"] == "ready"

    async def test_batch_ingestion_documents_queryable(self, ingestion_mgr, ingestion_kb):
        """After batch ingestion, documents should be queryable via RAG."""
        files = [
            ("facts.txt", b"The capital of France is Paris. It has the Eiffel Tower."),
        ]
        result = await ingestion_mgr.create_batch_upload(ingestion_kb, files)
        doc_id = result["documents"][0]["doc_id"]
        doc_dir = ingestion_kb.upload_dir / doc_id
        actual_path = str(doc_dir / result["documents"][0]["filename"])

        # Process through RAG pipeline
        await ingestion_mgr.process_document(ingestion_kb, doc_id, actual_path)

        # Query should return a response (LLM is mocked, but the pipeline runs)
        query_result = await ingestion_mgr.query(
            ingestion_kb, "What is the capital of France?", mode="naive"
        )
        assert "response" in query_result
        assert isinstance(query_result["response"], str)
        assert len(query_result["response"]) > 0

    async def test_batch_ingestion_with_markdown(self, ingestion_mgr, ingestion_kb):
        """Markdown files also take the fast path (direct ainsert)."""
        files = [
            ("readme.md", b"# Project Overview\n\nThis project uses RAG for document retrieval.\n"),
        ]
        result = await ingestion_mgr.create_batch_upload(ingestion_kb, files)
        doc_id = result["documents"][0]["doc_id"]
        doc_dir = ingestion_kb.upload_dir / doc_id
        actual_path = str(doc_dir / result["documents"][0]["filename"])

        await ingestion_mgr.process_document(ingestion_kb, doc_id, actual_path)

        status = await ingestion_mgr.get_document_status(ingestion_kb, doc_id)
        assert status["status"] == "ready"

    async def test_batch_full_lifecycle_with_real_processing(self, ingestion_mgr, ingestion_kb):
        """Complete lifecycle: upload → process all → verify status → query."""
        # 1. Upload batch
        files = [
            ("report.txt", b"Q4 revenue increased by 15 percent year over year."),
            ("summary.txt", b"The company expanded into three new markets in Asia."),
            ("notes.md", b"# Sprint Review\n\nCompleted 12 story points this sprint.\n"),
        ]
        result = await ingestion_mgr.create_batch_upload(ingestion_kb, files)
        batch_id = result["batch_id"]
        assert len(result["documents"]) == 3

        # 2. Process all documents through real RAG
        for doc in result["documents"]:
            doc_dir = ingestion_kb.upload_dir / doc["doc_id"]
            actual_path = str(doc_dir / doc["filename"])
            await ingestion_mgr.process_document(ingestion_kb, doc["doc_id"], actual_path)

        # 3. Verify batch is fully completed
        batch_status = await ingestion_mgr.get_batch_status(ingestion_kb, batch_id)
        assert batch_status["completed"] == 3
        assert batch_status["failed"] == 0
        assert batch_status["status"] == "completed"
        assert batch_status["progress_percent"] == 100.0

        # 4. List batches — completed batch should show correct counts
        batches = await ingestion_mgr.list_batches(ingestion_kb)
        our_batch = next(b for b in batches if b["batch_id"] == batch_id)
        ready_docs = [d for d in our_batch["documents"] if d["status"] == "ready"]
        assert len(ready_docs) == 3

        # 5. Query the KB — should get a response
        query_result = await ingestion_mgr.query(
            ingestion_kb, "What happened in Q4?", mode="naive"
        )
        assert "response" in query_result
        assert len(query_result["response"]) > 0
