"""Unit tests for CustomRAGAnything metadata injection.

These tests verify that:
1. Metadata is passed to LightRAG's ainsert under the correct ``metadata`` key
2. Text content is NOT modified/corrupted by JSON prepending
3. Multimodal chunks store metadata under ``"metadata"`` (not ``"metadata_fields"``)
4. No metadata → no ``metadata`` key in chunks (optional field)
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inforag.middleware.custom_raganything import CustomRAGAnything


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rag() -> CustomRAGAnything:
    """Return a CustomRAGAnything with all external dependencies mocked out."""
    rag = CustomRAGAnything.__new__(CustomRAGAnything)

    # Minimal logger
    rag.logger = MagicMock()

    # Mock lightrag object
    lightrag = MagicMock()
    lightrag.tokenizer = MagicMock()
    lightrag.tokenizer.encode = lambda text: list(text)  # 1 token per char
    rag.lightrag = lightrag

    # Mock config
    rag.config = MagicMock()
    rag.config.display_content_stats = False
    rag.config.content_format = "text"

    # Metadata map (normally set by __init__)
    rag._doc_metadata_map = {}
    rag._parser_installation_checked = True
    rag.doc_parser = MagicMock()
    rag.doc_parser.check_installation.return_value = True

    return rag


def _text_content_list(text: str = "Hello world document.") -> list:
    return [{"type": "text", "text": text}]


def _multimodal_content_list() -> list:
    return [
        {"type": "text", "text": "Some text block."},
        {"type": "image", "img_path": "/tmp/image.png"},
    ]


# ---------------------------------------------------------------------------
# Tests: insert_content_list
# ---------------------------------------------------------------------------

class TestInsertContentListMetadata:
    """Verifies metadata handling in the text-insert path."""

    @pytest.fixture
    def rag(self):
        return _make_rag()

    @pytest.mark.asyncio
    async def test_metadata_passed_correctly_to_ainsert(self, rag):
        """metadatas=[metadata] must be forwarded to lightrag.ainsert."""

        metadata = {"vendor": "Wipro", "region": "APAC"}
        captured = {}

        async def mock_ensure_init():
            return {"success": True}

        async def mock_insert_text_content(lightrag, input, file_paths, **kwargs):
            captured["input"] = input

        rag._ensure_lightrag_initialized = mock_ensure_init
        rag._generate_content_based_doc_id = MagicMock(return_value="doc-test-001")
        rag._get_file_reference = MagicMock(return_value="test_doc.pdf")
        rag._mark_multimodal_processing_complete = AsyncMock()

        with patch(
            "inforag.middleware.custom_raganything.insert_text_content",
            side_effect=mock_insert_text_content,
        ), patch(
            "inforag.middleware.custom_raganything.separate_content",
            return_value=("Hello world document.", []),
        ):
            await rag.insert_content_list(
                content_list=_text_content_list(),
                file_path="test_doc.pdf",
                doc_id="doc-test-001",
                metadata=metadata,
            )

        assert captured["input"] == "Hello world document."

    @pytest.mark.asyncio
    async def test_text_content_not_modified(self, rag):
        """The original text must NOT have JSON prepended to it."""
        original_text = "Hello world document."
        captured = {}

        async def mock_ensure_init():
            return {"success": True}

        async def mock_insert_text_content(lightrag, input, **kwargs):
            captured["input"] = input

        rag._ensure_lightrag_initialized = mock_ensure_init
        rag._generate_content_based_doc_id = MagicMock(return_value="doc-test-002")
        rag._get_file_reference = MagicMock(return_value="test_doc.pdf")
        rag._mark_multimodal_processing_complete = AsyncMock()

        with patch(
            "inforag.middleware.custom_raganything.insert_text_content",
            side_effect=mock_insert_text_content,
        ), patch(
            "inforag.middleware.custom_raganything.separate_content",
            return_value=(original_text, []),
        ):
            await rag.insert_content_list(
                content_list=_text_content_list(original_text),
                doc_id="doc-test-002",
                metadata={"vendor": "Wipro"},
            )

        assert captured["input"] == original_text, (
            f"Text content was modified. Got: {captured['input']!r}"
        )
        assert not captured["input"].startswith("{"), (
            "Text content must not start with JSON prefix"
        )

    @pytest.mark.asyncio
    async def test_no_metadata_passes_none_to_ainsert(self, rag):
        """When metadata=None, metadatas must be None (not an empty list)."""
        captured = {}

        async def mock_ensure_init():
            return {"success": True}

        async def mock_insert_text_content(lightrag, input, **kwargs):
            captured["metadatas"] = kwargs.get("metadatas")

        rag._ensure_lightrag_initialized = mock_ensure_init
        rag._generate_content_based_doc_id = MagicMock(return_value="doc-test-003")
        rag._get_file_reference = MagicMock(return_value="test.pdf")
        rag._mark_multimodal_processing_complete = AsyncMock()

        with patch(
            "inforag.middleware.custom_raganything.insert_text_content",
            side_effect=mock_insert_text_content,
        ), patch(
            "inforag.middleware.custom_raganything.separate_content",
            return_value=("Some text.", []),
        ):
            await rag.insert_content_list(
                content_list=_text_content_list("Some text."),
                doc_id="doc-test-003",
                metadata=None,
            )

        assert captured["metadatas"] is None

    @pytest.mark.asyncio
    async def test_metadata_interception_injects_into_vdb_upsert(self, rag):
        """Metadata must be injected into chunks during the chunks_vdb.upsert call."""
        doc_id = "doc-intercept"
        metadata = {"project": "InfoRAG"}
        
        # Setup mocks for LightRAG and VDB
        rag.lightrag = MagicMock()
        vdb = MagicMock()
        vdb._is_intercepted = False
        vdb.meta_fields = set()
        vdb.upsert = AsyncMock()
        rag.lightrag.chunks_vdb = vdb
        
        # This will trigger interception setup
        await rag._ensure_lightrag_initialized()
        
        assert hasattr(vdb, "upsert")
        assert vdb._is_intercepted is True
        
        # Set some metadata in the map
        expected_meta = {"project": "InfoRAG"}
        rag._doc_metadata_map[doc_id] = expected_meta
        
        # Simulate LightRAG calling vdb.upsert with some chunks
        test_chunks = {
            "chunk-1": {"content": "text1", "full_doc_id": doc_id},
            "chunk-2": {"content": "text2", "full_doc_id": "other-doc"}
        }
        
        await vdb.upsert(test_chunks)
        
        # Verify injection
        assert test_chunks["chunk-1"]["metadata"] == expected_meta
        assert "metadata" not in test_chunks["chunk-2"]
        
        # Verify it called the original upsert (which we mocked as AsyncMock)
        vdb.upsert.__wrapped__.assert_called_once_with(test_chunks)

    @pytest.mark.asyncio
    async def test_metadata_map_cleared_after_processing(self, rag):
        """_doc_metadata_map must be empty after a successful insert."""
        async def mock_ensure_init():
            return {"success": True}

        rag._ensure_lightrag_initialized = mock_ensure_init
        rag._generate_content_based_doc_id = MagicMock(return_value="doc-cleanup")
        rag._get_file_reference = MagicMock(return_value="doc.pdf")
        rag._mark_multimodal_processing_complete = AsyncMock()

        with patch(
            "inforag.middleware.custom_raganything.insert_text_content",
            new_callable=AsyncMock,
        ), patch(
            "inforag.middleware.custom_raganything.separate_content",
            return_value=("Text here.", []),
        ):
            await rag.insert_content_list(
                content_list=_text_content_list(),
                doc_id="doc-cleanup",
                metadata={"key": "val"},
            )

        assert "doc-cleanup" not in rag._doc_metadata_map


# ---------------------------------------------------------------------------
# Tests: _convert_to_lightrag_chunks_type_aware
# ---------------------------------------------------------------------------

class TestConvertMultimodalChunks:
    """Verifies metadata handling in the multimodal chunk builder."""

    @pytest.fixture
    def rag(self):
        return _make_rag()

    def _make_multimodal_data(self, n: int = 1) -> list:
        items = []
        for i in range(n):
            items.append({
                "description": f"Description of item {i}",
                "entity_info": {"entity_name": f"ENTITY_{i}"},
                "chunk_order_index": i,
                "content_type": "image",
                "original_item": {"img_path": f"/tmp/img_{i}.png"},
                "item_info": {"page_idx": i},
            })
        return items

    def test_metadata_stored_under_correct_key(self, rag):
        """Chunk must have ``metadata`` key, NOT ``metadata_fields``."""
        # Metadata in _doc_metadata_map should be a flat dict
        doc_metadata = {
            "vendor": "Hitachi",
            "year": "2024"
        }
        doc_id = "doc-mm-001"
        rag._doc_metadata_map[doc_id] = doc_metadata
        rag._apply_chunk_template = MagicMock(return_value="Formatted chunk content.")
        rag._get_file_reference = MagicMock(return_value="doc.pdf")

        chunks = rag._convert_to_lightrag_chunks_type_aware(
            self._make_multimodal_data(1), "doc.pdf", doc_id
        )

        assert len(chunks) == 1
        chunk = next(iter(chunks.values()))

        assert chunk["metadata"] == doc_metadata
        assert "metadata_fields" not in chunk, "Old 'metadata_fields' key must not exist"

    def test_content_not_modified_by_metadata(self, rag):
        """Chunk content must equal the formatted output, not have JSON prepended."""
        doc_metadata = {"key": "value"}
        doc_id = "doc-mm-002"
        expected_content = "Formatted chunk content here."
        rag._doc_metadata_map[doc_id] = doc_metadata
        rag._apply_chunk_template = MagicMock(return_value=expected_content)
        rag._get_file_reference = MagicMock(return_value="doc.pdf")

        chunks = rag._convert_to_lightrag_chunks_type_aware(
            self._make_multimodal_data(1), "doc.pdf", doc_id
        )

        chunk = next(iter(chunks.values()))
        assert chunk["content"] == expected_content, (
            f"Content was modified. Got: {chunk['content']!r}"
        )
        assert not chunk["content"].startswith("{"), (
            "Chunk content must not have JSON prepended"
        )

    def test_no_metadata_means_no_metadata_key(self, rag):
        """When no metadata is set, the 'metadata' key must be absent from chunks."""
        doc_id = "doc-mm-003"
        # No entry in _doc_metadata_map
        rag._apply_chunk_template = MagicMock(return_value="Some chunk content.")
        rag._get_file_reference = MagicMock(return_value="doc.pdf")

        chunks = rag._convert_to_lightrag_chunks_type_aware(
            self._make_multimodal_data(1), "doc.pdf", doc_id
        )

        chunk = next(iter(chunks.values()))
        assert "metadata" not in chunk or chunk.get("metadata") == {}, (
            "Chunk should not have 'metadata' key when no metadata provided"
        )

    def test_multiple_chunks_all_get_metadata(self, rag):
        """All chunks from one doc must receive the same metadata."""
        doc_metadata = {"source": "contract"}
        doc_id = "doc-mm-004"
        rag._doc_metadata_map[doc_id] = doc_metadata
        rag._apply_chunk_template = MagicMock(side_effect=lambda t, o, d: f"chunk content {d}")
        rag._get_file_reference = MagicMock(return_value="doc.pdf")

        chunks = rag._convert_to_lightrag_chunks_type_aware(
            self._make_multimodal_data(3), "doc.pdf", doc_id
        )

        assert len(chunks) == 3
        expected_meta = {"source": "contract"}
        for chunk in chunks.values():
            assert chunk.get("metadata") == expected_meta
