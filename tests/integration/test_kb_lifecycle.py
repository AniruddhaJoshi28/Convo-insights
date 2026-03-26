"""Integration tests for full KB lifecycle.

Tests KB CRUD, text insert, query, and deletion through real RAG + DB.
"""

import pytest

from inforag.exceptions import KnowledgebaseNotFoundError

pytestmark = pytest.mark.integration


class TestKBLifecycle:
    """Full KB lifecycle through real RAG + DB."""

    async def test_create_kb(self, integration_kb_manager):
        """Creates KB, verifies in-memory cache."""
        kb = await integration_kb_manager.create_kb("Lifecycle KB", "A test KB")

        assert kb.kb_id.startswith("kb-")
        assert kb.name == "Lifecycle KB"
        assert kb.description == "A test KB"
        assert kb.kb_id in integration_kb_manager._kbs

    async def test_create_and_list_kbs(self, integration_kb_manager):
        """Creates multiple KBs, lists them."""
        await integration_kb_manager.create_kb("KB Alpha")
        await integration_kb_manager.create_kb("KB Beta")

        kbs = integration_kb_manager.list_kbs()
        names = [kb.name for kb in kbs]
        assert "KB Alpha" in names
        assert "KB Beta" in names

    async def test_insert_text_into_kb(self, integration_kb_manager):
        """insert_text() creates doc in DB and calls lightrag.ainsert()."""
        kb = await integration_kb_manager.create_kb("Text Insert KB")
        doc_id = await integration_kb_manager.insert_text(
            kb, "The quick brown fox jumps over the lazy dog."
        )

        assert doc_id.startswith("doc-")

        # Verify doc recorded in DB
        docs, total = await integration_kb_manager.list_documents(kb)
        assert total >= 1
        doc_ids = [d["id"] for d in docs]
        assert doc_id in doc_ids

    async def test_query_kb_after_insert(self, integration_kb_manager):
        """Insert text, then query — returns LLM response."""
        kb = await integration_kb_manager.create_kb("Query After Insert KB")
        await integration_kb_manager.insert_text(
            kb, "InfoRAG is a multimodal RAG solution built on FastAPI."
        )

        result = await integration_kb_manager.query(kb, "What is InfoRAG?", mode="naive")
        assert "response" in result
        assert isinstance(result["response"], str)
        assert len(result["response"]) > 0

    async def test_query_modes(self, integration_kb_manager):
        """Test that naive mode works through real RAG (others need keyword extraction)."""
        kb = await integration_kb_manager.create_kb("Query Modes KB")
        await integration_kb_manager.insert_text(
            kb, "Python is a programming language used for web development."
        )

        # Naive mode is the simplest — it does vector search only
        result = await integration_kb_manager.query(kb, "What is Python?", mode="naive")
        assert "response" in result
        assert isinstance(result["response"], str)

    async def test_delete_kb(self, integration_kb_manager):
        """Create, delete, verify removed from cache."""
        kb = await integration_kb_manager.create_kb("Deletable KB")
        kb_id = kb.kb_id

        await integration_kb_manager.delete_kb(kb_id)

        assert kb_id not in integration_kb_manager._kbs
        with pytest.raises(KnowledgebaseNotFoundError):
            integration_kb_manager.get_kb(kb_id)

    async def test_kb_stats_after_insert(self, integration_kb_manager):
        """Stats reflect document count after insert."""
        kb = await integration_kb_manager.create_kb("Stats KB")
        await integration_kb_manager.insert_text(kb, "Some test content for stats.")

        stats = await integration_kb_manager.get_kb_stats(kb)
        assert stats["total_documents"] >= 1

    async def test_update_kb(self, integration_kb_manager):
        """Update KB name and description."""
        kb = await integration_kb_manager.create_kb("Original Name", "Original desc")

        updated = await integration_kb_manager.update_kb(
            kb.kb_id, name="Updated Name", description="Updated desc"
        )

        assert updated.name == "Updated Name"
        assert updated.description == "Updated desc"
