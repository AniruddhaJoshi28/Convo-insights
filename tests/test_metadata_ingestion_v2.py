"""Verification of DocumentManager metadata ingestion.

This test ensures that DocumentManager.process_document correctly calls
the CustomRAGAnything wrapper and DOES NOT prepend JSON metadata to the text.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path

import pytest

from inforag.services.document_manager import DocumentManager


@pytest.mark.asyncio
async def test_process_document_text_metadata_no_prepending():
    """Verify text documents are ingested without JSON prepending."""
    
    # Setup mocks
    mgr = MagicMock()
    mgr._ensure_rag_initialized = AsyncMock()
    mgr._db = None
    mgr.settings = MagicMock()
    mgr.settings.parser = "general"
    
    doc_mgr = DocumentManager(mgr)
    
    kb = MagicMock()
    kb.kb_id = "test_kb"
    kb._processing_semaphore = asyncio.Semaphore(1)
    kb._processing_tasks = {}
    kb.rag = AsyncMock() # This is our CustomRAGAnything mock
    
    doc_id = "doc_123"
    file_path = "test.txt"
    original_text = "This is a test document content."
    
    # Mock metadata
    mgr._metadata.get_document_metadata = AsyncMock(return_value={
        "metadata": [
            {"field_name": "vendor", "value": "Wipro"},
            {"field_name": "contract", "value": "ABC-123"}
        ]
    })
    
    # Mock Path.read_text
    with patch("pathlib.Path.read_text", return_value=original_text), \
         patch("inforag.services.document_manager.DocumentRepository"), \
         patch("inforag.services.document_manager._normalize_parser_mode", return_value="general"):
        
        await doc_mgr.process_document(kb, doc_id, file_path)
    
    # Verify insert_text_with_metadata was called instead of lightrag.ainsert
    assert kb.rag.insert_text_with_metadata.called
    
    call_args = kb.rag.insert_text_with_metadata.call_args
    kwargs = call_args.kwargs
    
    # Verify content is NOT modified
    assert kwargs["text"] == original_text
    assert not kwargs["text"].startswith("{")
    
    # Verify metadata is correct flat dict
    expected_metadata = {"vendor": "Wipro", "contract": "ABC-123"}
    assert kwargs["metadata"] == expected_metadata

    # Verify lightrag.ainsert was NOT called directly (since we used the wrapper)
    assert not kb.rag.lightrag.ainsert.called
