"""Tests for HybridParser routing logic (external-ocr, text, mode aliases).

Unit tests only — mock-based routing verification (no real parsers needed).
Docling integration tests live in test_docling.py.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestHybridParserRouting:
    """Test that HybridParser routes files to the correct backend (external-ocr mode)."""

    @pytest.fixture
    def hybrid_parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        parser = HybridParser(mode="external-ocr")
        # Mock the internal parsers to avoid needing real installations
        parser._paddle = MagicMock()
        parser._paddle.check_installation.return_value = True
        parser._paddle.parse_pdf.return_value = [{"type": "text", "text": "pdf content"}]
        parser._paddle.parse_image.return_value = [{"type": "text", "text": "image content"}]
        parser._paddle.parse_document.return_value = [{"type": "text", "text": "doc content"}]

        parser._docling = MagicMock()
        parser._docling.check_installation.return_value = True
        parser._docling.parse_office_doc.return_value = [{"type": "text", "text": "office content"}]
        parser._docling.parse_document.return_value = [{"type": "text", "text": "docling content"}]
        return parser

    def test_pdf_routes_to_paddle(self, hybrid_parser):
        hybrid_parser.parse_pdf("test.pdf")
        hybrid_parser._paddle.parse_pdf.assert_called_once()
        hybrid_parser._docling.parse_office_doc.assert_not_called()

    def test_image_routes_to_paddle(self, hybrid_parser):
        hybrid_parser.parse_image("photo.png")
        hybrid_parser._paddle.parse_image.assert_called_once()

    def test_docx_routes_to_docling(self, hybrid_parser):
        hybrid_parser.parse_office_doc("report.docx")
        hybrid_parser._docling.parse_office_doc.assert_called_once()
        hybrid_parser._paddle.parse_pdf.assert_not_called()

    def test_pptx_routes_to_docling(self, hybrid_parser):
        hybrid_parser.parse_office_doc("slides.pptx")
        hybrid_parser._docling.parse_office_doc.assert_called_once()

    def test_xlsx_routes_to_docling(self, hybrid_parser):
        hybrid_parser.parse_office_doc("data.xlsx")
        hybrid_parser._docling.parse_office_doc.assert_called_once()

    def test_html_routes_to_docling_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("page.html"))
        hybrid_parser._docling.parse_document.assert_called_once()

    def test_pdf_routes_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("report.pdf"))
        hybrid_parser._paddle.parse_document.assert_called_once()

    def test_png_routes_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("scan.png"))
        hybrid_parser._paddle.parse_document.assert_called_once()

    def test_jpg_routes_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("photo.jpg"))
        hybrid_parser._paddle.parse_document.assert_called_once()

    def test_docx_routes_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("memo.docx"))
        hybrid_parser._docling.parse_document.assert_called_once()

    def test_check_installation_both_ok(self, hybrid_parser):
        assert hybrid_parser.check_installation() is True

    def test_check_installation_paddle_only(self, hybrid_parser):
        hybrid_parser._docling.check_installation.return_value = False
        assert hybrid_parser.check_installation() is True  # one is enough

    def test_check_installation_neither(self, hybrid_parser):
        hybrid_parser._paddle.check_installation.return_value = False
        hybrid_parser._docling.check_installation.return_value = False
        assert hybrid_parser.check_installation() is False

    def test_get_routing_info(self, hybrid_parser):
        info = hybrid_parser.get_routing_info()
        assert info["parser"] == "external-ocr"
        assert info["paddle_installed"] is True
        assert info["docling_installed"] is True
        assert ".pdf" in info["routing"]["ppstructure"]["formats"]
        assert ".docx" in info["routing"]["docling"]["formats"]
        assert "simple" in info["routing"]
        assert "text_direct" in info["routing"]


class TestDoclingFormats:
    """Test that all expected formats route to the correct parser."""

    @pytest.fixture
    def hybrid_parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        parser = HybridParser(mode="external-ocr")
        parser._paddle = MagicMock()
        parser._docling = MagicMock()
        parser._paddle.parse_document.return_value = []
        parser._docling.parse_document.return_value = []
        return parser

    @pytest.mark.parametrize("ext", [".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".html", ".htm", ".xhtml"])
    def test_office_html_formats_route_to_docling(self, hybrid_parser, ext):
        hybrid_parser.parse_document(Path(f"file{ext}"))
        hybrid_parser._docling.parse_document.assert_called_once()

    @pytest.mark.parametrize("ext", [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp"])
    def test_image_formats_route_to_paddle(self, hybrid_parser, ext):
        hybrid_parser.parse_document(Path(f"file{ext}"))
        hybrid_parser._paddle.parse_document.assert_called_once()


class TestHybridParserTextMode:
    """Test that mode='text' always routes to SimpleParser."""

    @pytest.fixture
    def parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        p = HybridParser(mode="text")
        p._simple = MagicMock()
        p._simple.check_installation.return_value = True
        p._simple.can_handle.return_value = True
        p._simple.parse_document.return_value = [{"type": "text", "text": "simple"}]
        p._simple.parse_pdf.return_value = [{"type": "text", "text": "simple pdf"}]
        p._simple.parse_office_doc.return_value = [{"type": "text", "text": "simple office"}]
        p._simple.parse_image.side_effect = Exception("no OCR")
        return p

    def test_pdf_routes_to_simple(self, parser):
        parser.parse_document(Path("report.pdf"))
        parser._simple.parse_document.assert_called_once()

    def test_docx_routes_to_simple(self, parser):
        parser.parse_document(Path("memo.docx"))
        parser._simple.parse_document.assert_called_once()

    def test_xlsx_routes_to_simple(self, parser):
        parser.parse_document(Path("data.xlsx"))
        parser._simple.parse_document.assert_called_once()

    def test_image_routes_to_simple(self, parser):
        """In text mode, even images go to simple (which will raise)."""
        parser._simple.parse_document.side_effect = Exception("no OCR")
        with pytest.raises(Exception, match="no OCR"):
            parser.parse_document(Path("scan.png"))

    def test_check_installation_text_mode(self, parser):
        assert parser.check_installation() is True

    def test_check_installation_text_mode_not_installed(self, parser):
        parser._simple.check_installation.return_value = False
        assert parser.check_installation() is False


class TestHybridParserModeAliases:
    """Test that backward-compat aliases are normalized correctly."""

    def test_simple_alias_maps_to_text(self):
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="simple")
        assert p._mode == "text"

    def test_advanced_alias_maps_to_external_ocr(self):
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="advanced")
        assert p._mode == "external-ocr"

    def test_hybrid_alias_maps_to_external_ocr(self):
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="hybrid")
        assert p._mode == "external-ocr"

    def test_auto_alias_maps_to_text(self):
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="auto")
        assert p._mode == "text"

    def test_text_mode_unchanged(self):
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="text")
        assert p._mode == "text"

    def test_external_ocr_mode_unchanged(self):
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="external-ocr")
        assert p._mode == "external-ocr"

    def test_auto_alias_routes_to_simple(self):
        """Auto is aliased to text, so all files route to simple parser."""
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="auto")
        p._simple = MagicMock()
        p._simple.check_installation.return_value = True
        p._simple.parse_document.return_value = [{"type": "text", "text": "simple"}]
        p.parse_document(Path("report.pdf"))
        p._simple.parse_document.assert_called_once()

    def test_auto_alias_routing_info_shows_text(self):
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="auto")
        p._simple = MagicMock()
        p._simple.check_installation.return_value = True
        info = p.get_routing_info()
        assert info["parser"] == "text"


class TestParserModeNormalization:
    """Test the _normalize_parser_mode function in kb_manager."""

    def test_simple_to_text(self):
        from inforag.services.kb_manager import _normalize_parser_mode
        assert _normalize_parser_mode("simple") == "text"

    def test_advanced_to_external_ocr(self):
        from inforag.services.kb_manager import _normalize_parser_mode
        assert _normalize_parser_mode("advanced") == "external-ocr"

    def test_hybrid_to_external_ocr(self):
        from inforag.services.kb_manager import _normalize_parser_mode
        assert _normalize_parser_mode("hybrid") == "external-ocr"

    def test_auto_to_text(self):
        from inforag.services.kb_manager import _normalize_parser_mode
        assert _normalize_parser_mode("auto") == "text"

    def test_canonical_modes_unchanged(self):
        from inforag.services.kb_manager import _normalize_parser_mode
        assert _normalize_parser_mode("text") == "text"
        assert _normalize_parser_mode("vlm") == "vlm"
        assert _normalize_parser_mode("auto-vlm") == "auto-vlm"
        assert _normalize_parser_mode("external-ocr") == "external-ocr"


# ═══════════════════════════════════════════════════════════════════════════
# Docling Integration Tests — Real parsing with actual files
# ═══════════════════════════════════════════════════════════════════════════
