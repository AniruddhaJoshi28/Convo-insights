"""Integration tests for DB + service layer.

Tests that DB operations persist correctly and survive manager restarts.
"""

import pytest

from inforag.services.kb_manager import KnowledgebaseManager

pytestmark = pytest.mark.integration


class TestDBIntegration:
    """DB + service layer through real SQLite."""

    async def test_kb_persists_across_manager_restart(
        self, integration_settings, integration_db
    ):
        """Create KB, new manager instance with same DB, KB is loaded."""
        # First manager — create a KB
        manager1 = KnowledgebaseManager(integration_settings, integration_db)
        await manager1.initialize()
        kb = await manager1.create_kb("Persistent KB", "Should survive restart")
        kb_id = kb.kb_id
        await manager1.shutdown()

        # Second manager — same DB, should load the KB
        manager2 = KnowledgebaseManager(integration_settings, integration_db)
        await manager2.initialize()

        loaded_kb = manager2.get_kb(kb_id)
        assert loaded_kb.name == "Persistent KB"
        assert loaded_kb.description == "Should survive restart"
        await manager2.shutdown()

    async def test_document_crud_with_real_db(self, integration_kb_manager):
        """Upload, list, get status, delete document through real DB."""
        kb = await integration_kb_manager.create_kb("Doc CRUD KB")

        # Save upload
        doc_info = await integration_kb_manager.save_upload(
            kb, "test.txt", b"Hello, World!"
        )
        doc_id = doc_info["id"]
        assert doc_id.startswith("doc-")

        # List documents
        docs, total = await integration_kb_manager.list_documents(kb)
        assert total == 1
        assert docs[0]["id"] == doc_id
        assert docs[0]["filename"] == "test.txt"

        # Get document status
        status = await integration_kb_manager.get_document_status(kb, doc_id)
        assert status["doc_id"] == doc_id

        # Delete document
        await integration_kb_manager.delete_document(kb, doc_id)
        docs_after, total_after = await integration_kb_manager.list_documents(kb)
        assert total_after == 0

    async def test_metadata_field_crud(self, integration_kb_manager):
        """Create, list, rename, delete metadata fields through real DB."""
        kb = await integration_kb_manager.create_kb("Meta CRUD KB")

        # Create
        field = await integration_kb_manager.create_metadata_field(
            kb, "category", "string"
        )
        field_id = field["id"]
        assert field["name"] == "category"
        assert field["field_type"] == "string"

        # List
        fields = await integration_kb_manager.list_metadata_fields(kb)
        assert len(fields) == 1
        assert fields[0]["id"] == field_id

        # Rename
        updated = await integration_kb_manager.update_metadata_field(
            kb, field_id, "topic"
        )
        assert updated["name"] == "topic"

        # Delete
        await integration_kb_manager.delete_metadata_field(kb, field_id)
        fields_after = await integration_kb_manager.list_metadata_fields(kb)
        assert len(fields_after) == 0

    async def test_batch_upload_with_real_db(self, integration_kb_manager):
        """Create batch, add files, verify batch record in DB."""
        kb = await integration_kb_manager.create_kb("Batch DB KB")

        files = [
            ("file1.txt", b"Content of file 1"),
            ("file2.txt", b"Content of file 2"),
        ]
        batch = await integration_kb_manager.create_batch_upload(kb, files)

        assert batch["batch_id"].startswith("batch-")
        assert len(batch["documents"]) == 2
        assert len(batch["failed_uploads"]) == 0

        # Verify batch is retrievable from DB
        batch_info = await integration_kb_manager.get_batch_async(
            kb, batch["batch_id"]
        )
        assert batch_info["batch_id"] == batch["batch_id"]
        assert len(batch_info["documents"]) == 2

    async def test_claim_for_processing_succeeds_first_time(self, integration_kb_manager):
        """claim_for_processing returns 1 when document is in 'uploaded' status."""
        kb = await integration_kb_manager.create_kb("Claim Test KB")
        doc_info = await integration_kb_manager.save_upload(kb, "claim.txt", b"data")
        doc_id = doc_info["id"]

        async with integration_kb_manager._get_session() as session:
            from inforag.db.repositories import DocumentRepository
            repo = DocumentRepository(session)
            rows = await repo.claim_for_processing(doc_id, expected_status="uploaded")
            await session.commit()
        assert rows == 1

    async def test_claim_for_processing_fails_second_time(self, integration_kb_manager):
        """claim_for_processing returns 0 when document is already claimed."""
        kb = await integration_kb_manager.create_kb("Double Claim KB")
        doc_info = await integration_kb_manager.save_upload(kb, "double.txt", b"data")
        doc_id = doc_info["id"]

        # First claim — should succeed
        async with integration_kb_manager._get_session() as session:
            from inforag.db.repositories import DocumentRepository
            repo = DocumentRepository(session)
            rows1 = await repo.claim_for_processing(doc_id, expected_status="uploaded")
            await session.commit()
        assert rows1 == 1

        # Second claim — should fail (already processing)
        async with integration_kb_manager._get_session() as session:
            repo = DocumentRepository(session)
            rows2 = await repo.claim_for_processing(doc_id, expected_status="uploaded")
            await session.commit()
        assert rows2 == 0

    async def test_claim_updates_status_to_processing(self, integration_kb_manager):
        """After claim, document status should be 'processing'."""
        kb = await integration_kb_manager.create_kb("Status Check KB")
        doc_info = await integration_kb_manager.save_upload(kb, "status.txt", b"data")
        doc_id = doc_info["id"]

        async with integration_kb_manager._get_session() as session:
            from inforag.db.repositories import DocumentRepository
            repo = DocumentRepository(session)
            await repo.claim_for_processing(doc_id, expected_status="uploaded")
            await session.commit()

        # Verify status changed
        async with integration_kb_manager._get_session() as session:
            repo = DocumentRepository(session)
            row = await repo.get_by_id(doc_id)
            assert row.status == "processing"
