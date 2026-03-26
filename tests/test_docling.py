"""Docling integration tests — real parsing of .docx, .pptx, .html fixtures.

Requires: ``pip install -e ".[docling]"``
Marked as ``slow`` — skip with ``pytest -m "not slow"``.
"""

from pathlib import Path

import pytest

# Lazy detection — only import when actually running these tests
_docling_available = False
try:
    from raganything.parser import DoclingParser as _DoclingParser

    _docling_available = _DoclingParser().check_installation()
except Exception:
    pass

requires_docling = pytest.mark.skipif(
    not _docling_available,
    reason="Docling is not installed (pip install -e '.[docling]')",
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"

pytestmark = [pytest.mark.slow, requires_docling]


# ═══════════════════════════════════════════════════════════════════════════
# DOCX Parsing
# ═══════════════════════════════════════════════════════════════════════════


class TestDoclingDocxParsing:
    """Test real Docling parsing of .docx files."""

    @pytest.fixture
    def docx_path(self):
        return FIXTURES_DIR / "sample_architecture.docx"

    @pytest.fixture
    def output_dir(self, tmp_path):
        return str(tmp_path / "docling_docx_output")

    def test_docx_returns_content_blocks(self, docx_path, output_dir):
        """Docling parses .docx and returns non-empty content list."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_docx_extracts_title(self, docx_path, output_dir):
        """Docling extracts the document title from heading."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "InfoRAG Technical Architecture" in all_text

    def test_docx_extracts_body_text(self, docx_path, output_dir):
        """Docling extracts paragraph body text."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "enterprise-grade multimodal RAG" in all_text

    def test_docx_extracts_bullet_items(self, docx_path, output_dir):
        """Docling extracts bulleted list items as text blocks."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "NanoVectorDB" in all_text
        assert "Qdrant" in all_text

    def test_docx_extracts_tables(self, docx_path, output_dir):
        """Docling extracts tables with correct structure."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) >= 2, f"Expected at least 2 tables, got {len(tables)}"

    def test_docx_table_has_cells(self, docx_path, output_dir):
        """Table blocks contain table_body with cell data."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) > 0

        # First table should be the Storage Backend Matrix (5x4)
        table_body = tables[0].get("table_body", {})
        assert isinstance(table_body, dict)
        cells = table_body.get("table_cells", [])
        assert len(cells) > 0
        cell_texts = [c.get("text", "") for c in cells]
        assert "Dimension" in cell_texts
        assert "NetworkXStorage" in cell_texts

    def test_docx_all_blocks_have_type(self, docx_path, output_dir):
        """Every content block has a 'type' field."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        for i, block in enumerate(result):
            assert "type" in block, f"Block {i} missing 'type': {block}"
            assert block["type"] in ("text", "table", "equation", "image"), (
                f"Block {i} has unexpected type: {block['type']}"
            )

    def test_docx_text_blocks_have_page_idx(self, docx_path, output_dir):
        """Text blocks include page_idx metadata."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        text_blocks = [b for b in result if b.get("type") == "text"]
        for block in text_blocks:
            assert "page_idx" in block, f"Text block missing page_idx: {block}"


# ═══════════════════════════════════════════════════════════════════════════
# PPTX Parsing
# ═══════════════════════════════════════════════════════════════════════════


class TestDoclingPptxParsing:
    """Test real Docling parsing of .pptx files."""

    @pytest.fixture
    def pptx_path(self):
        return FIXTURES_DIR / "sample_presentation.pptx"

    @pytest.fixture
    def output_dir(self, tmp_path):
        return str(tmp_path / "docling_pptx_output")

    def test_pptx_returns_content_blocks(self, pptx_path, output_dir):
        """Docling parses .pptx and returns non-empty content list."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_pptx_extracts_slide_titles(self, pptx_path, output_dir):
        """Docling extracts slide title text."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "InfoRAG Platform Overview" in all_text
        assert "System Architecture" in all_text

    def test_pptx_extracts_bullet_points(self, pptx_path, output_dir):
        """Docling extracts bullet point content from slides."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "55 REST endpoints" in all_text
        assert "RAGService" in all_text

    def test_pptx_extracts_table(self, pptx_path, output_dir):
        """Docling extracts tables from slides."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) >= 1, f"Expected at least 1 table, got {len(tables)}"

        # Verify the Storage Backend Options table content
        table_body = tables[0].get("table_body", {})
        cells = table_body.get("table_cells", []) if isinstance(table_body, dict) else []
        cell_texts = [c.get("text", "") for c in cells]
        assert "Dimension" in cell_texts
        assert "NanoVectorDB" in cell_texts

    def test_pptx_extracts_multiple_slides(self, pptx_path, output_dir):
        """Docling captures content from all slides, not just the first."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        # Slide 1
        assert "InfoRAG Platform Overview" in all_text
        # Slide 3
        assert "Three-Tier Parser System" in all_text
        # Slide 5
        assert "Horizontal Scaling" in all_text

    def test_pptx_all_blocks_have_type(self, pptx_path, output_dir):
        """Every content block has a valid type field."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        for i, block in enumerate(result):
            assert "type" in block, f"Block {i} missing 'type'"
            assert block["type"] in ("text", "table", "equation", "image")


# ═══════════════════════════════════════════════════════════════════════════
# HTML Parsing
# ═══════════════════════════════════════════════════════════════════════════


class TestDoclingHtmlParsing:
    """Test real Docling parsing of .html files."""

    @pytest.fixture
    def html_path(self):
        return FIXTURES_DIR / "sample_api_reference.html"

    @pytest.fixture
    def output_dir(self, tmp_path):
        return str(tmp_path / "docling_html_output")

    def test_html_returns_content_blocks(self, html_path, output_dir):
        """Docling parses .html and returns non-empty content list."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_html_extracts_headings(self, html_path, output_dir):
        """Docling extracts heading text from HTML."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "InfoRAG API Reference" in all_text
        assert "Authentication" in all_text

    def test_html_extracts_paragraph_text(self, html_path, output_dir):
        """Docling extracts paragraph content from HTML."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "55 REST endpoints" in all_text

    def test_html_extracts_table(self, html_path, output_dir):
        """Docling extracts HTML tables."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) >= 1, f"Expected at least 1 table, got {len(tables)}"

    def test_html_table_contains_api_groups(self, html_path, output_dir):
        """The API endpoint table has expected content."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) > 0

        table_body = tables[0].get("table_body", {})
        cells = table_body.get("table_cells", []) if isinstance(table_body, dict) else []
        cell_texts = [c.get("text", "") for c in cells]
        assert "Group" in cell_texts
        assert "Knowledge Graph" in cell_texts

    def test_html_extracts_list_items(self, html_path, output_dir):
        """Docling extracts list items from HTML."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        # Query modes from <ul>
        assert "local" in all_text.lower()
        assert "global" in all_text.lower()
        assert "hybrid" in all_text.lower()


# ═══════════════════════════════════════════════════════════════════════════
# Auto Mode → Docling Routing
# ═══════════════════════════════════════════════════════════════════════════


class TestDoclingViaAutoMode:
    """Test that auto mode correctly routes to Docling when available."""

    @pytest.fixture
    def output_dir(self, tmp_path):
        return str(tmp_path / "auto_output")

    def test_auto_mode_routes_docx_to_docling(self, output_dir):
        """Auto mode uses Docling for .docx when Docling is installed."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        resolved_parser, name = parser._get_parser_for_ext(".docx")
        assert name == "docling"

    def test_auto_mode_routes_pptx_to_docling(self, output_dir):
        """Auto mode uses Docling for .pptx when Docling is installed."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        _, name = parser._get_parser_for_ext(".pptx")
        assert name == "docling"

    def test_auto_mode_routes_html_to_docling(self, output_dir):
        """Auto mode uses Docling for .html when Docling is installed."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        _, name = parser._get_parser_for_ext(".html")
        assert name == "docling"

    def test_auto_mode_parses_docx(self, output_dir):
        """Auto mode actually parses .docx via Docling."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        result = parser.parse_document(
            FIXTURES_DIR / "sample_architecture.docx",
            output_dir=output_dir,
        )
        assert len(result) > 0
        text_blocks = [b for b in result if b.get("type") == "text"]
        assert any("InfoRAG" in b.get("text", "") for b in text_blocks)

    def test_auto_mode_parses_pptx(self, output_dir):
        """Auto mode actually parses .pptx via Docling."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        result = parser.parse_document(
            FIXTURES_DIR / "sample_presentation.pptx",
            output_dir=output_dir,
        )
        assert len(result) > 0
        text_blocks = [b for b in result if b.get("type") == "text"]
        assert any("InfoRAG" in b.get("text", "") for b in text_blocks)

    def test_docling_check_installation_true(self):
        """Verify check_installation() reports True for Docling."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        assert parser._check_docling() is True

    def test_routing_info_shows_docling_installed(self):
        """get_routing_info() correctly reports Docling as installed."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        info = parser.get_routing_info()
        assert info["docling_installed"] is True
        assert ".docx" in info["routing"]["docling"]["formats"]
        assert ".pptx" in info["routing"]["docling"]["formats"]
        assert ".html" in info["routing"]["docling"]["formats"]
