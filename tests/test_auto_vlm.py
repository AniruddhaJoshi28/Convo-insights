"""Tests for auto-vlm parser mode — per-page hybrid routing.

Unit tests only — all external dependencies (pdfplumber, PyMuPDF, VLM API) are mocked.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inforag.services.document_manager import DocumentManager


# ---------------------------------------------------------------------------
# Shared mock setup for pdfplumber and fitz (PyMuPDF)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_pdfplumber():
    """Provide a mock pdfplumber module for all tests."""
    mock_mod = MagicMock()
    with patch.dict(sys.modules, {"pdfplumber": mock_mod}):
        yield mock_mod


@pytest.fixture(autouse=True)
def mock_fitz():
    """Provide a mock fitz (PyMuPDF) module for all tests."""
    mock_mod = MagicMock()
    with patch.dict(sys.modules, {"fitz": mock_mod}):
        yield mock_mod


class TestDetectImagePagesEmbedded:
    """Test _detect_image_pages_embedded using mocked pdfplumber."""

    def test_pages_with_images_detected(self, mock_pdfplumber):
        mock_page_0 = MagicMock()
        mock_page_0.images = []
        mock_page_1 = MagicMock()
        mock_page_1.images = [{"x0": 0, "top": 0}]
        mock_page_2 = MagicMock()
        mock_page_2.images = []
        mock_page_3 = MagicMock()
        mock_page_3.images = [{"x0": 10}]

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page_0, mock_page_1, mock_page_2, mock_page_3]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)
        mock_pdfplumber.open.return_value = mock_pdf

        result = DocumentManager._detect_image_pages_embedded("test.pdf")
        assert result == {1, 3}

    def test_no_image_pages(self, mock_pdfplumber):
        mock_page = MagicMock()
        mock_page.images = []

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page, mock_page]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)
        mock_pdfplumber.open.return_value = mock_pdf

        result = DocumentManager._detect_image_pages_embedded("test.pdf")
        assert result == set()

    def test_all_image_pages(self, mock_pdfplumber):
        mock_page = MagicMock()
        mock_page.images = [{"x0": 0}]

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page, mock_page, mock_page]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)
        mock_pdfplumber.open.return_value = mock_pdf

        result = DocumentManager._detect_image_pages_embedded("test.pdf")
        assert result == {0, 1, 2}


class TestDetectImagePagesRender:
    """Test _detect_image_pages_render using mocked PyMuPDF."""

    def test_raster_images_detected(self, mock_fitz):
        mock_page_0 = MagicMock()
        mock_page_0.get_images.return_value = []
        mock_page_0.get_drawings.return_value = []

        mock_page_1 = MagicMock()
        mock_page_1.get_images.return_value = [("xref", 0, 0, 0, 0, 0, 0)]

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=2)
        mock_doc.__getitem__ = MagicMock(side_effect=[mock_page_0, mock_page_1])
        mock_fitz.open.return_value = mock_doc

        result = DocumentManager._detect_image_pages_render("test.pdf")
        assert result == {1}

    def test_vector_drawings_detected(self, mock_fitz):
        mock_page = MagicMock()
        mock_page.get_images.return_value = []
        mock_page.get_drawings.return_value = [{}] * 10

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc

        result = DocumentManager._detect_image_pages_render("test.pdf")
        assert result == {0}

    def test_few_drawings_not_detected(self, mock_fitz):
        mock_page = MagicMock()
        mock_page.get_images.return_value = []
        mock_page.get_drawings.return_value = [{}] * 3

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc

        result = DocumentManager._detect_image_pages_render("test.pdf")
        assert result == set()


class TestAutoVlmExtractTextPages:
    """Test _auto_vlm_extract_text_pages using mocked pdfplumber."""

    def test_extracts_text_and_tables(self, mock_pdfplumber):
        mock_page = MagicMock()
        mock_page.extract_tables.return_value = [
            [["Col1", "Col2"], ["val1", "val2"]]
        ]
        mock_page.find_tables.return_value = [MagicMock(bbox=(0, 0, 100, 50))]

        mock_filtered = MagicMock()
        mock_filtered.extract_text.return_value = "Hello world"
        mock_page.filter.return_value = mock_filtered

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)
        mock_pdfplumber.open.return_value = mock_pdf

        result = DocumentManager._auto_vlm_extract_text_pages("test.pdf", {0})
        assert len(result) == 2
        types = {b["type"] for b in result}
        assert "table" in types
        assert "text" in types
        assert all(b["page_idx"] == 0 for b in result)

    def test_only_specified_pages(self, mock_pdfplumber):
        pages = []
        for text in ["Page zero", "Page one", "Page two"]:
            p = MagicMock()
            p.extract_text.return_value = text
            p.extract_tables.return_value = []
            pages.append(p)

        mock_pdf = MagicMock()
        mock_pdf.pages = pages
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)
        mock_pdfplumber.open.return_value = mock_pdf

        result = DocumentManager._auto_vlm_extract_text_pages("test.pdf", {0, 2})
        assert len(result) == 2
        page_indices = {b["page_idx"] for b in result}
        assert page_indices == {0, 2}


class TestAutoVlmRenderPages:
    """Test _auto_vlm_render_pages using mocked PyMuPDF."""

    def test_renders_specified_pages(self, mock_fitz, tmp_path):
        mock_pix = MagicMock()
        mock_page = MagicMock()
        mock_page.get_pixmap.return_value = mock_pix

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=5)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz.open.return_value = mock_doc

        result = DocumentManager._auto_vlm_render_pages(
            "test.pdf", [1, 3], str(tmp_path),
        )

        assert len(result) == 2
        assert mock_pix.save.call_count == 2
        mock_doc.__getitem__.assert_any_call(1)
        mock_doc.__getitem__.assert_any_call(3)


class TestAutoVlmProcessDocument:
    """Test auto-vlm routing in process_document."""

    @pytest.fixture
    def manager(self, tmp_path):
        from inforag.config import Settings
        from inforag.services.kb_manager import KnowledgebaseManager

        settings = Settings(
            parser="auto-vlm",
            auto_vlm_detection="embedded",
            working_dir=str(tmp_path / "working"),
            upload_dir=str(tmp_path / "uploads"),
            parser_output_dir=str(tmp_path / "parser_output"),
            kb_storage_dir=str(tmp_path / "kbs"),
            llm_api_key="test-key",
            llm_model="test-model",
        )
        return KnowledgebaseManager(settings=settings, database=None)

    @pytest.fixture
    def mock_kb(self, tmp_path):
        from inforag.services.kb_manager import KBInstance
        from datetime import datetime, timezone

        kb = KBInstance(
            kb_id="kb-test",
            name="test",
            description="",
            base_dir=tmp_path / "kb-test",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.insert_content_list = AsyncMock()
        kb._initialized = True
        kb._processing_semaphore = asyncio.Semaphore(5)
        return kb

    @pytest.mark.asyncio
    async def test_auto_vlm_pdf_calls_process_pdf(self, manager, mock_kb, tmp_path):
        """Test that auto-vlm with PDF calls _auto_vlm_process_pdf."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"fake pdf")

        with (
            patch.object(manager._document, "_auto_vlm_process_pdf", new_callable=AsyncMock) as mock_process,
            patch.object(manager, "_ensure_rag_initialized", new_callable=AsyncMock),
        ):
            mock_process.return_value = None
            await manager.process_document(mock_kb, "doc-1", str(pdf_path))
            mock_process.assert_called_once_with(str(pdf_path), mock_kb, "doc-1")

    @pytest.mark.asyncio
    async def test_auto_vlm_image_routes_to_vlm(self, manager, mock_kb, tmp_path):
        """Images in auto-vlm mode go directly to VLM extraction."""
        img_path = tmp_path / "photo.png"
        img_path.write_bytes(b"fake image")

        with (
            patch.object(manager._document, "_vlm_extract_content", new_callable=AsyncMock) as mock_vlm,
            patch.object(manager, "_ensure_rag_initialized", new_callable=AsyncMock),
        ):
            mock_vlm.return_value = [{"type": "text", "content": "extracted", "page_idx": 0}]
            await manager.process_document(mock_kb, "doc-1", str(img_path))
            mock_vlm.assert_called_once_with([str(img_path)], mock_kb)

    @pytest.mark.asyncio
    async def test_auto_vlm_office_falls_back_to_text(self, manager, mock_kb, tmp_path):
        """Office docs in auto-vlm mode fall back to text parser."""
        docx_path = tmp_path / "memo.docx"
        docx_path.write_bytes(b"fake docx")

        with (
            patch.object(manager, "_get_vlm_fallback_parser") as mock_get_parser,
            patch.object(manager, "_ensure_rag_initialized", new_callable=AsyncMock),
        ):
            mock_parser = MagicMock()
            mock_parser.parse_document.return_value = [
                {"type": "text", "content": "doc content", "page_idx": 0}
            ]
            mock_get_parser.return_value = mock_parser

            await manager.process_document(mock_kb, "doc-1", str(docx_path))
            mock_get_parser.assert_called_once()

    @pytest.mark.asyncio
    async def test_auto_vlm_unsupported_ext_raises(self, manager, mock_kb, tmp_path):
        """Unsupported extensions in auto-vlm mode raise an error."""
        from inforag.exceptions import UnsupportedFileTypeError

        html_path = tmp_path / "page.html"
        html_path.write_bytes(b"<html></html>")

        with patch.object(manager, "_ensure_rag_initialized", new_callable=AsyncMock):
            with pytest.raises(UnsupportedFileTypeError):
                await manager.process_document(mock_kb, "doc-1", str(html_path))


class TestAutoVlmProcessPdf:
    """Test the _auto_vlm_process_pdf orchestrator."""

    @pytest.fixture
    def manager(self, tmp_path):
        from inforag.config import Settings
        from inforag.services.kb_manager import KnowledgebaseManager

        settings = Settings(
            parser="auto-vlm",
            auto_vlm_detection="embedded",
            working_dir=str(tmp_path / "working"),
            upload_dir=str(tmp_path / "uploads"),
            parser_output_dir=str(tmp_path / "parser_output"),
            kb_storage_dir=str(tmp_path / "kbs"),
            llm_api_key="test-key",
            llm_model="test-model",
        )
        return KnowledgebaseManager(settings=settings, database=None)

    @pytest.fixture
    def mock_kb(self, tmp_path):
        from inforag.services.kb_manager import KBInstance
        from datetime import datetime, timezone

        kb = KBInstance(
            kb_id="kb-test",
            name="test",
            description="",
            base_dir=tmp_path / "kb-test",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        kb.rag = MagicMock()
        kb.rag.insert_content_list = AsyncMock()
        return kb

    @pytest.mark.asyncio
    async def test_all_text_pages(self, manager, mock_kb, tmp_path):
        """All pages text-only: pdfplumber only, no VLM calls."""
        pdf_path = str(tmp_path / "text.pdf")

        text_content = [
            {"type": "text", "content": "Page 0 text", "page_idx": 0},
            {"type": "text", "content": "Page 1 text", "page_idx": 1},
        ]

        with (
            patch.object(manager._document, "_detect_image_pages_embedded", return_value=set()),
            patch.object(manager._document, "_get_pdf_page_count", return_value=2),
            patch.object(manager._document, "_auto_vlm_extract_text_pages", return_value=text_content),
            patch.object(manager._document, "_vlm_extract_content", new_callable=AsyncMock) as mock_vlm,
        ):
            await manager._document._auto_vlm_process_pdf(pdf_path, mock_kb, "doc-1")
            mock_vlm.assert_not_called()
            mock_kb.rag.insert_content_list.assert_called_once()
            args = mock_kb.rag.insert_content_list.call_args
            assert len(args.kwargs["content_list"]) == 2

    @pytest.mark.asyncio
    async def test_all_image_pages(self, manager, mock_kb, tmp_path):
        """All pages have images: VLM only, no pdfplumber text extraction."""
        pdf_path = str(tmp_path / "scanned.pdf")

        vlm_content = [
            {"type": "text", "content": "VLM page 0", "page_idx": 0},
            {"type": "text", "content": "VLM page 1", "page_idx": 1},
        ]

        with (
            patch.object(manager._document, "_detect_image_pages_embedded", return_value={0, 1}),
            patch.object(manager._document, "_get_pdf_page_count", return_value=2),
            patch.object(manager._document, "_auto_vlm_extract_text_pages") as mock_text,
            patch.object(manager._document, "_auto_vlm_render_pages", return_value=["p0.png", "p1.png"]),
            patch.object(manager._document, "_vlm_extract_content", new_callable=AsyncMock, return_value=vlm_content),
        ):
            await manager._document._auto_vlm_process_pdf(pdf_path, mock_kb, "doc-1")
            mock_text.assert_not_called()
            mock_kb.rag.insert_content_list.assert_called_once()

    @pytest.mark.asyncio
    async def test_mixed_pages(self, manager, mock_kb, tmp_path):
        """Mixed: pages 0,2 text-only; page 1 has image."""
        pdf_path = str(tmp_path / "mixed.pdf")

        text_content = [
            {"type": "text", "content": "Page 0", "page_idx": 0},
            {"type": "text", "content": "Page 2", "page_idx": 2},
        ]
        vlm_content = [
            {"type": "text", "content": "VLM page 1", "page_idx": 0},
        ]

        with (
            patch.object(manager._document, "_detect_image_pages_embedded", return_value={1}),
            patch.object(manager._document, "_get_pdf_page_count", return_value=3),
            patch.object(manager._document, "_auto_vlm_extract_text_pages", return_value=text_content),
            patch.object(manager._document, "_auto_vlm_render_pages", return_value=["p1.png"]),
            patch.object(manager._document, "_vlm_extract_content", new_callable=AsyncMock, return_value=vlm_content),
        ):
            await manager._document._auto_vlm_process_pdf(pdf_path, mock_kb, "doc-1")

            mock_kb.rag.insert_content_list.assert_called_once()
            inserted = mock_kb.rag.insert_content_list.call_args.kwargs["content_list"]
            assert len(inserted) == 3
            # VLM page index remapped from local 0 → original 1
            vlm_block = [b for b in inserted if "VLM" in b.get("content", "")]
            assert len(vlm_block) == 1
            assert vlm_block[0]["page_idx"] == 1
            # Sorted by page_idx
            page_indices = [b["page_idx"] for b in inserted]
            assert page_indices == sorted(page_indices)

    @pytest.mark.asyncio
    async def test_render_detection_mode(self, manager, mock_kb, tmp_path):
        """Render detection mode uses _detect_image_pages_render."""
        manager.settings.auto_vlm_detection = "render"
        pdf_path = str(tmp_path / "charts.pdf")

        with (
            patch.object(manager._document, "_detect_image_pages_render", return_value=set()) as mock_render,
            patch.object(manager._document, "_detect_image_pages_embedded") as mock_embedded,
            patch.object(manager._document, "_get_pdf_page_count", return_value=1),
            patch.object(manager._document, "_auto_vlm_extract_text_pages", return_value=[
                {"type": "text", "content": "text", "page_idx": 0},
            ]),
        ):
            await manager._document._auto_vlm_process_pdf(pdf_path, mock_kb, "doc-1")
            mock_render.assert_called_once()
            mock_embedded.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_result_raises(self, manager, mock_kb, tmp_path):
        """Empty extraction result should raise ValueError."""
        pdf_path = str(tmp_path / "blank.pdf")

        with (
            patch.object(manager._document, "_detect_image_pages_embedded", return_value=set()),
            patch.object(manager._document, "_get_pdf_page_count", return_value=1),
            patch.object(manager._document, "_auto_vlm_extract_text_pages", return_value=[]),
        ):
            with pytest.raises(ValueError, match="no content"):
                await manager._document._auto_vlm_process_pdf(pdf_path, mock_kb, "doc-1")
