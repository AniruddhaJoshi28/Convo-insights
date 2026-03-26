"""SimpleParser — lightweight text extraction using pure Python libraries.

Extracts text and tables from PDF, DOCX, PPTX, XLSX using:
- pdfplumber (PDF text + table extraction with structure) — preferred
- pypdf     (PDF text-only fallback if pdfplumber not installed)
- python-docx (DOCX paragraphs + tables)
- python-pptx (PPTX slide text + tables)
- openpyxl (XLSX cell values)

No OCR, formula recognition, or image extraction.
For documents that are primarily text, this is sufficient and avoids
the heavy download of PaddleOCR or Docling.

Install::

    pip install -e ".[simple]"
"""

import logging
from pathlib import Path
from typing import Any, Optional, Union

from raganything.parser import Parser

from inforag.exceptions import ParserNotAvailableError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Guarded imports — these may or may not be installed.
# ---------------------------------------------------------------------------

_pdfplumber = None
try:
    import pdfplumber as _pdfplumber
except ImportError:
    pass

_pypdf = None
try:
    import pypdf as _pypdf
except ImportError:
    pass

_docx = None
try:
    import docx as _docx
except ImportError:
    pass

_pptx = None
try:
    import pptx as _pptx
except ImportError:
    pass

_openpyxl = None
try:
    import openpyxl as _openpyxl
except ImportError:
    pass


class SimpleParser(Parser):
    """Lightweight text-only parser for PDF, DOCX, PPTX, XLSX.

    Returns content in RAGAnything's ``list[dict]`` format so it can be
    fed directly to ``RAGAnything.insert_content_list()``.

    Limitations:
    - **No OCR** — image-only PDFs will return empty content
    - **No layout analysis** — reading order comes from the file structure
    - **No image extraction** — images in documents are skipped
    - **No legacy binary formats** — ``.doc``, ``.ppt``, ``.xls`` require Docling
    - **No HTML** — HTML parsing requires Docling
    """

    # Modern Office XML formats + PDF
    SIMPLE_FORMATS = {".pdf", ".docx", ".pptx", ".xlsx"}

    # ---------------------------------------------------------------------------
    # Public API (Parser interface)
    # ---------------------------------------------------------------------------

    def parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Route to the appropriate extraction method by file extension."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext == ".pdf":
            return self.parse_pdf(file_path, output_dir, method, lang, **kwargs)
        if ext == ".docx":
            return self._parse_docx(file_path)
        if ext == ".pptx":
            return self._parse_pptx(file_path)
        if ext == ".xlsx":
            return self._parse_xlsx(file_path)

        raise ValueError(
            f"SimpleParser does not support '{ext}'. "
            f"Supported: {', '.join(sorted(self.SIMPLE_FORMATS))}. "
            "For images, .doc, .ppt, .xls, or HTML use the advanced parser."
        )

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Extract text and tables from PDF.

        Uses pdfplumber (preferred) for text + structured table extraction,
        falling back to pypdf (text-only) if pdfplumber is not installed.
        """
        if _pdfplumber is not None:
            return self._parse_pdf_pdfplumber(pdf_path)
        if _pypdf is not None:
            return self._parse_pdf_pypdf(pdf_path)

        raise ParserNotAvailableError(
            "simple/pdf",
            "pdfplumber or pypdf is required. "
            'Install with: pip install -e ".[simple]"',
        )

    # ---------------------------------------------------------------------------
    # PDF backends
    # ---------------------------------------------------------------------------

    def _parse_pdf_pdfplumber(
        self, pdf_path: Union[str, Path]
    ) -> list[dict[str, Any]]:
        """Extract text + tables from PDF using pdfplumber."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        content_list: list[dict[str, Any]] = []

        with _pdfplumber.open(str(pdf_path)) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                # --- Tables ---------------------------------------------------
                tables = page.extract_tables() or []
                table_bboxes = []
                if tables:
                    # Remember table bounding boxes so we can exclude them
                    # from the free-form text extraction.
                    for tbl_obj in page.find_tables():
                        table_bboxes.append(tbl_obj.bbox)

                    for table in tables:
                        md = self._table_to_markdown(table)
                        if md:
                            content_list.append({
                                "type": "table",
                                "table_body": md,
                                "table_caption": [],
                                "table_footnote": [],
                                "img_path": "",
                                "page_idx": page_idx,
                            })

                # --- Text (excluding table regions) ---------------------------
                if table_bboxes:
                    # Crop page to exclude table areas
                    filtered_page = page
                    for bbox in table_bboxes:
                        # pdfplumber bbox: (x0, top, x1, bottom)
                        filtered_page = filtered_page.filter(
                            lambda obj, b=bbox: not (
                                obj.get("x0", 0) >= b[0] - 1
                                and obj.get("top", 0) >= b[1] - 1
                                and obj.get("x1", 0) <= b[2] + 1
                                and obj.get("bottom", 0) <= b[3] + 1
                            )
                        )
                    text = filtered_page.extract_text()
                else:
                    text = page.extract_text()

                if text and text.strip():
                    content_list.append({
                        "type": "text",
                        "text": text.strip(),
                        "page_idx": page_idx,
                    })

        if not content_list:
            logger.warning(
                "SimpleParser: no text extracted from %s "
                "(may be a scanned/image-only PDF — use advanced parser for OCR)",
                pdf_path,
            )

        return content_list

    def _parse_pdf_pypdf(self, pdf_path: Union[str, Path]) -> list[dict[str, Any]]:
        """Extract text from PDF using pypdf (text-only, no table structure)."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        reader = _pypdf.PdfReader(str(pdf_path))
        content_list: list[dict[str, Any]] = []

        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                content_list.append({
                    "type": "text",
                    "text": text.strip(),
                    "page_idx": page_idx,
                })

        if not content_list:
            logger.warning(
                "SimpleParser: no text extracted from %s "
                "(may be a scanned/image-only PDF — use advanced parser for OCR)",
                pdf_path,
            )

        return content_list

    def parse_image(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Not supported — images require OCR (advanced parser)."""
        raise ParserNotAvailableError(
            "simple/image",
            "Image parsing requires OCR. Install PaddleOCR with: "
            'pip install -e ".[paddle]"',
        )

    def parse_office_doc(
        self,
        doc_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse Office document (DOCX/PPTX/XLSX)."""
        doc_path = Path(doc_path)
        ext = doc_path.suffix.lower()
        if ext == ".docx":
            return self._parse_docx(doc_path)
        if ext == ".pptx":
            return self._parse_pptx(doc_path)
        if ext == ".xlsx":
            return self._parse_xlsx(doc_path)
        raise ParserNotAvailableError(
            "simple/office",
            f"SimpleParser cannot handle '{ext}'. "
            'For .doc/.ppt/.xls install Docling: pip install -e ".[docling]"',
        )

    def check_installation(self) -> bool:
        """True if at least one extraction library is importable."""
        return any([
            _pdfplumber is not None,
            _pypdf is not None,
            _docx is not None,
            _pptx is not None,
            _openpyxl is not None,
        ])

    def can_handle(self, ext: str) -> bool:
        """True if the library for *ext* is available."""
        ext = ext.lower()
        if ext == ".pdf":
            return _pdfplumber is not None or _pypdf is not None
        if ext == ".docx":
            return _docx is not None
        if ext == ".pptx":
            return _pptx is not None
        if ext == ".xlsx":
            return _openpyxl is not None
        return False

    def get_routing_info(self) -> dict[str, Any]:
        """Return parser status and routing info for the health endpoint."""
        pdf_backend = (
            "pdfplumber" if _pdfplumber is not None
            else "pypdf" if _pypdf is not None
            else None
        )
        capabilities = ["text_extraction"]
        if _pdfplumber is not None:
            capabilities.append("pdf_table_extraction")

        return {
            "parser": "simple",
            "simple_installed": self.check_installation(),
            "routing": {
                "simple": {
                    "formats": sorted(self.SIMPLE_FORMATS),
                    "installed": self.check_installation(),
                    "install_command": 'pip install -e ".[simple]"',
                    "capabilities": capabilities,
                    "per_format": {
                        ".pdf": _pdfplumber is not None or _pypdf is not None,
                        ".docx": _docx is not None,
                        ".pptx": _pptx is not None,
                        ".xlsx": _openpyxl is not None,
                    },
                    "pdf_backend": pdf_backend,
                },
                "text_direct": {
                    "formats": [".csv", ".md", ".txt"],
                    "installed": True,
                    "install_command": None,
                    "capabilities": ["direct_text_insert"],
                },
            },
        }

    # ---------------------------------------------------------------------------
    # Private helpers
    # ---------------------------------------------------------------------------

    @staticmethod
    def _table_to_markdown(table: list[list]) -> str:
        """Convert a pdfplumber table (list of rows) to markdown."""
        if not table:
            return ""

        # Clean cells: replace None with empty string, strip whitespace
        cleaned = []
        for row in table:
            if row is None:
                continue
            cleaned.append([str(cell).strip() if cell else "" for cell in row])

        if not cleaned:
            return ""

        # Determine column count from widest row
        col_count = max(len(row) for row in cleaned)

        # Pad rows to equal length
        for row in cleaned:
            while len(row) < col_count:
                row.append("")

        # Build markdown table
        lines = []
        # Header row
        lines.append("| " + " | ".join(cleaned[0]) + " |")
        lines.append("| " + " | ".join(["---"] * col_count) + " |")
        # Data rows
        for row in cleaned[1:]:
            lines.append("| " + " | ".join(row) + " |")

        return "\n".join(lines)

    # ---------------------------------------------------------------------------
    # Private extraction methods
    # ---------------------------------------------------------------------------

    def _parse_docx(self, docx_path: Union[str, Path]) -> list[dict[str, Any]]:
        """Extract text and tables from a DOCX file using python-docx."""
        if _docx is None:
            raise ParserNotAvailableError(
                "simple/docx",
                'python-docx is required. Install with: pip install -e ".[simple]"',
            )

        docx_path = Path(docx_path)
        if not docx_path.exists():
            raise FileNotFoundError(f"DOCX file not found: {docx_path}")

        doc = _docx.Document(str(docx_path))
        content_list: list[dict[str, Any]] = []

        # Paragraphs → single text block
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if paragraphs:
            content_list.append({
                "type": "text",
                "text": "\n\n".join(paragraphs),
                "page_idx": 0,
            })

        # Tables → table blocks
        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(" | ".join(cells))
            if rows:
                content_list.append({
                    "type": "table",
                    "table_body": "\n".join(rows),
                    "table_caption": [],
                    "table_footnote": [],
                    "img_path": "",
                    "page_idx": 0,
                })

        if not content_list:
            logger.warning("SimpleParser: no content extracted from %s", docx_path)

        return content_list

    def _parse_pptx(self, pptx_path: Union[str, Path]) -> list[dict[str, Any]]:
        """Extract text and tables from a PPTX file using python-pptx."""
        if _pptx is None:
            raise ParserNotAvailableError(
                "simple/pptx",
                'python-pptx is required. Install with: pip install -e ".[simple]"',
            )

        pptx_path = Path(pptx_path)
        if not pptx_path.exists():
            raise FileNotFoundError(f"PPTX file not found: {pptx_path}")

        prs = _pptx.Presentation(str(pptx_path))
        content_list: list[dict[str, Any]] = []

        for slide_idx, slide in enumerate(prs.slides):
            texts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        if para.text.strip():
                            texts.append(para.text.strip())
                if shape.has_table:
                    rows = []
                    for row in shape.table.rows:
                        cells = [cell.text.strip() for cell in row.cells]
                        rows.append(" | ".join(cells))
                    if rows:
                        content_list.append({
                            "type": "table",
                            "table_body": "\n".join(rows),
                            "table_caption": [],
                            "table_footnote": [],
                            "img_path": "",
                            "page_idx": slide_idx,
                        })
            if texts:
                content_list.append({
                    "type": "text",
                    "text": "\n\n".join(texts),
                    "page_idx": slide_idx,
                })

        if not content_list:
            logger.warning("SimpleParser: no content extracted from %s", pptx_path)

        return content_list

    def _parse_xlsx(self, xlsx_path: Union[str, Path]) -> list[dict[str, Any]]:
        """Extract cell values from an XLSX file using openpyxl."""
        if _openpyxl is None:
            raise ParserNotAvailableError(
                "simple/xlsx",
                'openpyxl is required. Install with: pip install -e ".[simple]"',
            )

        xlsx_path = Path(xlsx_path)
        if not xlsx_path.exists():
            raise FileNotFoundError(f"XLSX file not found: {xlsx_path}")

        wb = _openpyxl.load_workbook(str(xlsx_path), read_only=True, data_only=True)
        content_list: list[dict[str, Any]] = []

        try:
            for sheet_idx, sheet_name in enumerate(wb.sheetnames):
                ws = wb[sheet_name]
                rows = []
                for row in ws.iter_rows(values_only=True):
                    cells = [str(cell) if cell is not None else "" for cell in row]
                    if any(c.strip() for c in cells):
                        rows.append(" | ".join(cells))
                if rows:
                    content_list.append({
                        "type": "table",
                        "table_body": "\n".join(rows),
                        "table_caption": [sheet_name],
                        "table_footnote": [],
                        "img_path": "",
                        "page_idx": sheet_idx,
                    })
        finally:
            wb.close()

        if not content_list:
            logger.warning("SimpleParser: no content extracted from %s", xlsx_path)

        return content_list
