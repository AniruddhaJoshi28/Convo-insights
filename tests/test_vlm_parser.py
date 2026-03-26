"""Tests for VLM parser mode — vision-language model document extraction."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inforag.services.document_manager import DocumentManager
from inforag.services.kb_manager import (
    KnowledgebaseManager,
    VLM_EXTRACTION_PROMPT,
    VLM_FALLBACK_EXTENSIONS,
    VLM_IMAGE_EXTENSIONS,
    VLM_SUPPORTED_EXTENSIONS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def vlm_settings(tmp_path):
    """Settings configured for VLM parser mode."""
    from inforag.config import Settings

    return Settings(
        parser="vlm",
        kb_storage_dir=str(tmp_path / "kbs"),
        working_dir=str(tmp_path / "rag"),
        upload_dir=str(tmp_path / "uploads"),
        parser_output_dir=str(tmp_path / "parser_output"),
        llm_api_key="test-key",
        vision_api_key="test-vision-key",
        vision_model="gpt-4o",
        vision_api_base="https://api.openai.com/v1",
    )


@pytest.fixture
def manager(vlm_settings):
    """KnowledgebaseManager with VLM settings (no DB)."""
    return KnowledgebaseManager(settings=vlm_settings)


# ---------------------------------------------------------------------------
# Constants and Configuration
# ---------------------------------------------------------------------------


class TestVLMConstants:
    """Verify VLM extension sets are defined correctly."""

    def test_pdf_in_supported(self):
        assert ".pdf" in VLM_SUPPORTED_EXTENSIONS

    def test_images_in_supported(self):
        for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"):
            assert ext in VLM_SUPPORTED_EXTENSIONS

    def test_office_in_fallback(self):
        for ext in (".docx", ".pptx", ".xlsx"):
            assert ext in VLM_FALLBACK_EXTENSIONS

    def test_no_overlap_between_supported_and_fallback(self):
        assert VLM_SUPPORTED_EXTENSIONS & VLM_FALLBACK_EXTENSIONS == set()

    def test_extraction_prompt_requests_json(self):
        assert "JSON" in VLM_EXTRACTION_PROMPT
        assert "text_content" in VLM_EXTRACTION_PROMPT
        assert "tables" in VLM_EXTRACTION_PROMPT


# ---------------------------------------------------------------------------
# _vlm_convert_to_images
# ---------------------------------------------------------------------------


class TestVLMConvertToImages:
    """Test PDF→image conversion and image passthrough."""

    def test_image_file_returned_directly(self, tmp_path):
        """Image files should be returned as-is without conversion."""
        img = tmp_path / "photo.png"
        img.write_bytes(b"\x89PNG fake image data")

        result = DocumentManager._vlm_convert_to_images(str(img), str(tmp_path))

        assert result == [str(img)]

    def test_image_extensions_passthrough(self, tmp_path):
        """All VLM_IMAGE_EXTENSIONS should pass through without PyMuPDF."""
        for ext in VLM_IMAGE_EXTENSIONS:
            img = tmp_path / f"test{ext}"
            img.write_bytes(b"fake image data")
            result = DocumentManager._vlm_convert_to_images(str(img), str(tmp_path))
            assert result == [str(img)], f"Failed for extension {ext}"

    def test_pdf_converts_to_page_images(self, tmp_path):
        """PDF files should be converted to page images via PyMuPDF."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        # Mock PyMuPDF (fitz)
        mock_page = MagicMock()
        mock_pix = MagicMock()
        mock_page.get_pixmap.return_value = mock_pix

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=3)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)

        mock_fitz = MagicMock()
        mock_fitz.open.return_value = mock_doc
        mock_fitz.Matrix.return_value = MagicMock()

        with patch.dict("sys.modules", {"fitz": mock_fitz}):
            result = DocumentManager._vlm_convert_to_images(
                str(pdf_path), str(tmp_path)
            )

        assert len(result) == 3
        assert mock_pix.save.call_count == 3
        mock_doc.close.assert_called_once()

    def test_pdf_missing_pymupdf_raises(self, tmp_path):
        """Should raise ImportError when PyMuPDF not installed."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch.dict("sys.modules", {"fitz": None}):
            with pytest.raises(ImportError, match="PyMuPDF"):
                DocumentManager._vlm_convert_to_images(str(pdf_path), str(tmp_path))


# ---------------------------------------------------------------------------
# _vlm_parse_response
# ---------------------------------------------------------------------------


class TestVLMParseResponse:
    """Test JSON response parsing from VLM output."""

    def test_valid_json(self):
        response = json.dumps({
            "text_content": "Hello world",
            "tables": [{"markdown": "| A | B |\n|---|---|\n| 1 | 2 |"}],
        })
        result = DocumentManager._vlm_parse_response(response, "page_0.png")
        assert result["text_content"] == "Hello world"
        assert len(result["tables"]) == 1

    def test_json_with_code_fences(self):
        response = '```json\n{"text_content": "Fenced", "tables": []}\n```'
        result = DocumentManager._vlm_parse_response(response, "page_0.png")
        assert result["text_content"] == "Fenced"

    def test_json_with_bare_fences(self):
        response = '```\n{"text_content": "Bare fenced", "tables": []}\n```'
        result = DocumentManager._vlm_parse_response(response, "page_0.png")
        assert result["text_content"] == "Bare fenced"

    def test_invalid_json_returns_raw_text(self):
        response = "This is not JSON at all"
        result = DocumentManager._vlm_parse_response(response, "page_0.png")
        assert result["text_content"] == "This is not JSON at all"
        assert result["tables"] == []

    def test_non_dict_json_returns_as_text(self):
        response = '"just a string"'
        result = DocumentManager._vlm_parse_response(response, "page_0.png")
        assert result["text_content"] == "just a string"
        assert result["tables"] == []

    def test_empty_content(self):
        response = json.dumps({"text_content": "", "tables": []})
        result = DocumentManager._vlm_parse_response(response, "page_0.png")
        assert result["text_content"] == ""
        assert result["tables"] == []

    def test_whitespace_around_json(self):
        response = '  \n  {"text_content": "Padded", "tables": []}  \n  '
        result = DocumentManager._vlm_parse_response(response, "page_0.png")
        assert result["text_content"] == "Padded"


# ---------------------------------------------------------------------------
# _vlm_extract_content
# ---------------------------------------------------------------------------


class TestVLMExtractContent:
    """Test content extraction pipeline (mocked VLM calls)."""

    @pytest.mark.asyncio
    async def test_extracts_text_and_tables(self, manager, tmp_path):
        """Should produce text and table content blocks from VLM responses."""
        # Create fake image files
        img1 = tmp_path / "page_0.png"
        img1.write_bytes(b"fake image")
        img2 = tmp_path / "page_1.png"
        img2.write_bytes(b"fake image")

        # Mock the vision call
        vlm_responses = [
            {"text_content": "Page 1 text", "tables": [{"markdown": "| A |\n|---|\n| 1 |"}]},
            {"text_content": "Page 2 text", "tables": []},
        ]
        call_count = {"n": 0}

        async def mock_vlm_call(self_arg, img_path, kb):
            idx = call_count["n"]
            call_count["n"] += 1
            return vlm_responses[idx]

        kb = MagicMock()

        with patch.object(DocumentManager, "_vlm_call_vision", mock_vlm_call):
            result = await manager._document._vlm_extract_content([str(img1), str(img2)], kb)

        # Should have 3 blocks: text+table from page 0, text from page 1
        assert len(result) == 3
        text_blocks = [b for b in result if b["type"] == "text"]
        table_blocks = [b for b in result if b["type"] == "table"]
        assert len(text_blocks) == 2
        assert len(table_blocks) == 1

    @pytest.mark.asyncio
    async def test_preserves_page_order(self, manager, tmp_path):
        """Content blocks should be sorted by page index."""
        imgs = []
        for i in range(3):
            p = tmp_path / f"page_{i}.png"
            p.write_bytes(b"fake")
            imgs.append(str(p))

        async def mock_vlm_call(self_arg, img_path, kb):
            return {"text_content": f"Page {Path(img_path).stem}", "tables": []}

        kb = MagicMock()

        with patch.object(DocumentManager, "_vlm_call_vision", mock_vlm_call):
            result = await manager._document._vlm_extract_content(imgs, kb)

        page_indices = [b["page_idx"] for b in result]
        assert page_indices == sorted(page_indices)

    @pytest.mark.asyncio
    async def test_empty_pages_skipped(self, manager, tmp_path):
        """Pages with empty text and no tables should produce no blocks."""
        img = tmp_path / "blank.png"
        img.write_bytes(b"fake")

        async def mock_vlm_call(self_arg, img_path, kb):
            return {"text_content": "", "tables": []}

        kb = MagicMock()

        with patch.object(DocumentManager, "_vlm_call_vision", mock_vlm_call):
            result = await manager._document._vlm_extract_content([str(img)], kb)

        assert result == []


# ---------------------------------------------------------------------------
# _vlm_call_vision
# ---------------------------------------------------------------------------


class TestVLMCallVision:
    """Test vision model API call construction."""

    @pytest.mark.asyncio
    async def test_constructs_multimodal_messages(self, manager, tmp_path):
        """Should build OpenAI vision-format messages with base64 image."""
        img = tmp_path / "test.png"
        img.write_bytes(b"\x89PNG fake image content")

        kb = MagicMock()
        captured_kwargs = {}

        async def mock_complete(model, prompt, **kwargs):
            captured_kwargs.update(kwargs)
            return json.dumps({"text_content": "Extracted text", "tables": []})

        with patch(
            "lightrag.llm.openai.openai_complete_if_cache", mock_complete
        ):
            result = await manager._document._vlm_call_vision(str(img), kb)

        assert result["text_content"] == "Extracted text"
        # Verify multimodal messages were constructed
        msgs = captured_kwargs.get("messages", [])
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        content_parts = msgs[0]["content"]
        assert any(p["type"] == "image_url" for p in content_parts)
        assert any(p["type"] == "text" for p in content_parts)

    @pytest.mark.asyncio
    async def test_uses_vision_model_settings(self, manager, tmp_path):
        """Should use vision_model, vision_api_key, vision_api_base from settings."""
        img = tmp_path / "test.jpg"
        img.write_bytes(b"\xff\xd8 fake jpeg")

        kb = MagicMock()
        kb.llm_api_key = None  # No per-KB override → falls back to settings
        kb.llm_api_base = None
        captured = {}

        async def mock_complete(model, prompt, **kwargs):
            captured["model"] = model
            captured["api_key"] = kwargs.get("api_key")
            captured["base_url"] = kwargs.get("base_url")
            captured["messages"] = kwargs.get("messages")
            return json.dumps({"text_content": "ok", "tables": []})

        with patch(
            "lightrag.llm.openai.openai_complete_if_cache", mock_complete
        ):
            result = await manager._document._vlm_call_vision(str(img), kb)

        assert captured["model"] == "gpt-4o"
        assert captured["api_key"] == "test-vision-key"
        assert captured["base_url"] == "https://api.openai.com/v1"
        # Check messages contain image_url content
        msgs = captured["messages"]
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        content = msgs[0]["content"]
        assert any(c["type"] == "image_url" for c in content)
        assert any(c["type"] == "text" for c in content)


# ---------------------------------------------------------------------------
# process_document VLM branch
# ---------------------------------------------------------------------------


class TestProcessDocumentVLM:
    """Test the VLM branch in process_document()."""

    @pytest.mark.asyncio
    async def test_vlm_branch_for_pdf(self, manager, tmp_path):
        """PARSER=vlm + .pdf should use VLM extraction path."""
        import asyncio

        kb = MagicMock()
        kb.kb_id = "kb-test"
        kb._processing_semaphore = asyncio.Semaphore(5)
        kb._processing_tasks = {}
        kb._graph_stats_cache = None
        kb.parser_output_dir = tmp_path / "parser_output"

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        manager._ensure_rag_initialized = AsyncMock()
        manager._db = None

        content_blocks = [
            {"type": "text", "content": "Extracted text from VLM", "page_idx": 0}
        ]

        with patch.object(
            DocumentManager, "_vlm_convert_to_images",
            return_value=[str(tmp_path / "page_0.png")],
        ), patch.object(
            manager._document, "_vlm_extract_content",
            new_callable=AsyncMock,
            return_value=content_blocks,
        ):
            kb.rag = MagicMock()
            kb.rag.insert_content_list = AsyncMock()

            await manager.process_document(kb, "doc-123", str(pdf_path))

            kb.rag.insert_content_list.assert_called_once_with(
                content_list=content_blocks,
                file_path=str(pdf_path),
                doc_id="doc-123",
            )

    @pytest.mark.asyncio
    async def test_vlm_branch_for_image(self, manager, tmp_path):
        """PARSER=vlm + .png should use VLM extraction path."""
        import asyncio

        kb = MagicMock()
        kb.kb_id = "kb-test"
        kb._processing_semaphore = asyncio.Semaphore(5)
        kb._processing_tasks = {}
        kb._graph_stats_cache = None
        kb.parser_output_dir = tmp_path / "parser_output"

        img_path = tmp_path / "scan.png"
        img_path.write_bytes(b"\x89PNG fake")

        manager._ensure_rag_initialized = AsyncMock()
        manager._db = None

        content_blocks = [
            {"type": "text", "content": "OCR text from image", "page_idx": 0}
        ]

        with patch.object(
            DocumentManager, "_vlm_convert_to_images",
            return_value=[str(img_path)],
        ), patch.object(
            manager._document, "_vlm_extract_content",
            new_callable=AsyncMock,
            return_value=content_blocks,
        ):
            kb.rag = MagicMock()
            kb.rag.insert_content_list = AsyncMock()

            await manager.process_document(kb, "doc-456", str(img_path))

            kb.rag.insert_content_list.assert_called_once()

    @pytest.mark.asyncio
    async def test_vlm_fallback_for_docx(self, manager, tmp_path):
        """PARSER=vlm + .docx should fall back to simple parser."""
        import asyncio

        kb = MagicMock()
        kb.kb_id = "kb-test"
        kb._processing_semaphore = asyncio.Semaphore(5)
        kb._processing_tasks = {}
        kb._graph_stats_cache = None
        kb.parser_output_dir = tmp_path / "parser_output"

        docx_path = tmp_path / "doc.docx"
        docx_path.write_bytes(b"PK fake docx")

        manager._ensure_rag_initialized = AsyncMock()
        manager._db = None

        mock_parser = MagicMock()
        mock_parser.parse_document.return_value = [
            {"type": "text", "content": "Docx content", "page_idx": 0}
        ]

        with patch.object(manager, "_get_vlm_fallback_parser", return_value=mock_parser):
            kb.rag = MagicMock()
            kb.rag.insert_content_list = AsyncMock()

            await manager.process_document(kb, "doc-789", str(docx_path))

            mock_parser.parse_document.assert_called_once_with(
                str(docx_path), "text", str(kb.parser_output_dir),
            )
            kb.rag.insert_content_list.assert_called_once()

    @pytest.mark.asyncio
    async def test_vlm_unsupported_extension_raises(self, manager, tmp_path):
        """PARSER=vlm + .html should raise UnsupportedFileTypeError."""
        import asyncio

        from inforag.exceptions import UnsupportedFileTypeError

        kb = MagicMock()
        kb.kb_id = "kb-test"
        kb._processing_semaphore = asyncio.Semaphore(5)
        kb._processing_tasks = {}
        kb._graph_stats_cache = None

        html_path = tmp_path / "page.html"
        html_path.write_bytes(b"<html>test</html>")

        manager._ensure_rag_initialized = AsyncMock()
        manager._db = None

        with pytest.raises(UnsupportedFileTypeError):
            await manager.process_document(kb, "doc-err", str(html_path))

    @pytest.mark.asyncio
    async def test_text_files_bypass_vlm(self, manager, tmp_path):
        """Even with PARSER=vlm, .txt files should use the fast text path."""
        import asyncio

        kb = MagicMock()
        kb.kb_id = "kb-test"
        kb._processing_semaphore = asyncio.Semaphore(5)
        kb._processing_tasks = {}
        kb._graph_stats_cache = None

        txt_path = tmp_path / "notes.txt"
        txt_path.write_text("Plain text content", encoding="utf-8")

        manager._ensure_rag_initialized = AsyncMock()
        manager._db = None

        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.lightrag.ainsert = AsyncMock()

        await manager.process_document(kb, "doc-txt", str(txt_path))

        kb.rag.lightrag.ainsert.assert_called_once_with(
            "Plain text content", ids="doc-txt"
        )

    @pytest.mark.asyncio
    async def test_vlm_empty_extraction_raises(self, manager, tmp_path):
        """Should raise ValueError if VLM extraction returns no content."""
        import asyncio

        kb = MagicMock()
        kb.kb_id = "kb-test"
        kb._processing_semaphore = asyncio.Semaphore(5)
        kb._processing_tasks = {}
        kb._graph_stats_cache = None
        kb.parser_output_dir = tmp_path / "parser_output"

        pdf_path = tmp_path / "empty.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        manager._ensure_rag_initialized = AsyncMock()
        manager._db = None

        with patch.object(
            DocumentManager, "_vlm_convert_to_images",
            return_value=[str(tmp_path / "page_0.png")],
        ), patch.object(
            manager._document, "_vlm_extract_content",
            new_callable=AsyncMock,
            return_value=[],
        ):
            with pytest.raises(ValueError, match="VLM extraction returned no content"):
                await manager.process_document(kb, "doc-empty", str(pdf_path))


# ---------------------------------------------------------------------------
# Health endpoint — VLM parser info
# ---------------------------------------------------------------------------


class TestVLMHealthEndpoint:
    """Test the /config/parsers endpoint returns VLM-specific info."""

    def test_vlm_parser_info_structure(self):
        """_get_vlm_parser_info returns expected structure."""
        from inforag.routers.v1.health import _get_vlm_parser_info

        with patch.dict("sys.modules", {"fitz": MagicMock()}):
            info = _get_vlm_parser_info()

        assert info["parser"] == "vlm"
        assert "pymupdf_installed" in info
        assert "routing" in info
        assert "vlm_extraction" in info["routing"]
        assert "text_fallback" in info["routing"]
        assert "text_direct" in info["routing"]

    def test_vlm_parser_info_pymupdf_not_installed(self):
        """When PyMuPDF is not installed, pymupdf_installed should be False."""
        from inforag.routers.v1.health import _get_vlm_parser_info

        with patch.dict("sys.modules", {"fitz": None}):
            # fitz=None will cause ImportError
            info = _get_vlm_parser_info()

        assert info["pymupdf_installed"] is False
