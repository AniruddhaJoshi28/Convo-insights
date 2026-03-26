"""HybridParser — routes by file type to the best available parser.

Three parser tiers (from lightest to heaviest):

1. **text_direct** — ``.txt``, ``.md``, ``.csv`` handled by kb_manager (no parser)
2. **text** — pypdf / python-docx / python-pptx / openpyxl for text extraction
3. **external-ocr** — PaddleOCR PP-StructureV3 + Docling for layout, OCR, formulas

The ``mode`` constructor parameter controls which tiers are used:

- ``"text"``         — always use SimpleParser (lightweight text extraction)
- ``"external-ocr"`` — always use PaddleOCR / Docling (fail if not installed)

Backward-compat aliases: ``simple`` → ``text``, ``advanced`` → ``external-ocr``,
``hybrid`` → ``external-ocr``, ``auto`` → ``text``.

Note: ``vlm`` and ``auto-vlm`` modes are handled by kb_manager directly,
not by HybridParser.

Install tiers::

    pip install -e ".[simple]"          # text extraction
    pip install -e ".[paddle]"          # PaddleOCR for PDFs / images
    pip install -e ".[docling]"         # Docling for Office / HTML
    pip install -e ".[paddle,docling]"  # full external-ocr parsing

No GPL dependencies.
"""

import logging
from pathlib import Path
from typing import Any, Optional, Union

from raganything.parser import Parser

from inforag.exceptions import ParserNotAvailableError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional parser classes — guarded imports so the module loads even when
# paddleocr / docling / simple libs are not installed.
# ---------------------------------------------------------------------------

_PPStructureV3Parser: Optional[type] = None
try:
    from inforag.parser.ppstructure_parser import PPStructureV3Parser as _PPStructureV3Parser
except ImportError:
    pass

_DoclingParser: Optional[type] = None
try:
    from raganything.parser import DoclingParser as _DoclingParser
except ImportError:
    pass

_SimpleParser: Optional[type] = None
try:
    from inforag.parser.simple_parser import SimpleParser as _SimpleParser
except ImportError:
    pass


class HybridParser(Parser):
    """Multi-tier parser: routes files to the best available backend.

    Routing (``mode="text"``):
    - PDF/DOCX/PPTX/XLSX → SimpleParser (text extraction)

    Routing (``mode="external-ocr"``):
    - PDF/Images → PaddleOCR PP-StructureV3
    - Office/HTML → Docling
    - TXT/MD/CSV → handled by kb_manager before reaching the parser
    """

    # Backward-compat aliases
    _MODE_ALIASES: dict[str, str] = {
        "simple": "text",
        "advanced": "external-ocr",
        "hybrid": "external-ocr",
        "auto": "text",
    }

    DOCLING_FORMATS = {
        ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
        ".html", ".htm", ".xhtml",
    }

    # Formats that SimpleParser can handle as a fallback
    SIMPLE_FALLBACK_FORMATS = {".pdf", ".docx", ".pptx", ".xlsx"}

    def __init__(self, mode: str = "external-ocr") -> None:
        super().__init__()
        # Normalize backward-compat aliases
        self._mode = self._MODE_ALIASES.get(mode, mode)
        self._paddle: Optional[Any] = None
        self._docling: Optional[Any] = None
        self._simple: Optional[Any] = None

    # -- Lazy parser accessors -----------------------------------------------

    @property
    def paddle(self):
        """Lazily create PPStructureV3Parser; raises if not installed."""
        if self._paddle is None:
            if _PPStructureV3Parser is None:
                raise ParserNotAvailableError(
                    "ppstructure",
                    "Install PaddleOCR with: pip install -e \".[paddle]\"",
                )
            self._paddle = _PPStructureV3Parser()
        return self._paddle

    @property
    def docling(self):
        """Lazily create DoclingParser; raises if not installed."""
        if self._docling is None:
            if _DoclingParser is None:
                raise ParserNotAvailableError(
                    "docling",
                    "Install Docling with: pip install -e \".[docling]\"",
                )
            self._docling = _DoclingParser()
        return self._docling

    @property
    def simple(self):
        """Lazily create SimpleParser; raises if not installed."""
        if self._simple is None:
            if _SimpleParser is None:
                raise ParserNotAvailableError(
                    "simple",
                    "Install simple parser libs with: pip install -e \".[simple]\"",
                )
            self._simple = _SimpleParser()
        return self._simple

    # -- Routing -------------------------------------------------------------

    def _get_parser_for_ext(self, ext: str) -> tuple[Any, str]:
        """Return (parser, parser_name) based on extension and mode.

        Raises ``ParserNotAvailableError`` if no parser is available.
        """
        if self._mode == "text":
            return self.simple, "simple"

        # external-ocr — no fallback
        if ext in self.DOCLING_FORMATS:
            return self.docling, "docling"
        return self.paddle, "ppstructure"

    # -- Parse methods -------------------------------------------------------

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse PDF using the best available parser."""
        parser, name = self._get_parser_for_ext(".pdf")
        self._ensure_installed(parser, name, ".pdf")
        logger.info("HybridParser: routing PDF to %s: %s", name, pdf_path)
        return parser.parse_pdf(pdf_path, output_dir, method, lang, **kwargs)

    def parse_image(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse image using PP-StructureV3 (no simple fallback for images)."""
        parser, name = self._get_parser_for_ext(".png")  # images always go to paddle
        self._ensure_installed(parser, name, "image")
        logger.info("HybridParser: routing image to %s: %s", name, image_path)
        return parser.parse_image(image_path, output_dir, lang=lang, **kwargs)

    def parse_office_doc(
        self,
        doc_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse Office document using the best available parser."""
        ext = Path(doc_path).suffix.lower()
        parser, name = self._get_parser_for_ext(ext)
        self._ensure_installed(parser, name, ext)
        logger.info("HybridParser: routing Office doc to %s: %s", name, doc_path)
        if name == "simple":
            return parser.parse_office_doc(doc_path, output_dir, lang=lang, **kwargs)
        return self.docling.parse_office_doc(doc_path, output_dir, lang=lang, **kwargs)

    def parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Route to the appropriate parser based on file extension and mode."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        parser, name = self._get_parser_for_ext(ext)

        # Double-check the parser's own installation state
        if not parser.check_installation():
            self._raise_not_available(name, ext)

        logger.info("HybridParser: routing %s (%s) to %s [mode=%s]",
                     file_path.name, ext, name, self._mode)
        return parser.parse_document(file_path, method, output_dir, lang, **kwargs)

    # -- Installation helpers ------------------------------------------------

    def _ensure_installed(self, parser: Any, name: str, ext: str) -> None:
        """Verify that the resolved parser is actually installed."""
        if not parser.check_installation():
            self._raise_not_available(name, ext)

    @staticmethod
    def _raise_not_available(name: str, ext: str) -> None:
        if name == "ppstructure":
            raise ParserNotAvailableError(
                "ppstructure",
                f"PaddleOCR is required for {ext} files. "
                "Install with: pip install -e \".[paddle]\"",
            )
        if name == "docling":
            raise ParserNotAvailableError(
                "docling",
                f"Docling is required for {ext} files. "
                "Install with: pip install -e \".[docling]\"",
            )
        raise ParserNotAvailableError(
            "simple",
            f"Simple parser libs required for {ext} files. "
            "Install with: pip install -e \".[simple]\"",
        )

    def check_installation(self) -> bool:
        """Check if at least one parser backend is available for the mode."""
        if self._mode == "text":
            ok = self._check_simple()
            if not ok:
                logger.warning("SimpleParser libs are not installed")
            return ok

        # external-ocr mode
        paddle_ok = self._check_paddle()
        docling_ok = self._check_docling()

        if not paddle_ok:
            logger.warning("PP-StructureV3 (PaddleOCR) is not installed")
        if not docling_ok:
            logger.warning("Docling is not installed")

        return paddle_ok or docling_ok

    def _check_paddle(self) -> bool:
        """Check PaddleOCR/paddlex availability without raising."""
        if self._paddle is not None:
            try:
                return self._paddle.check_installation()
            except Exception:
                return False
        if _PPStructureV3Parser is None:
            return False
        try:
            return _PPStructureV3Parser().check_installation()
        except Exception:
            return False

    def _check_docling(self) -> bool:
        """Check Docling availability without raising."""
        if self._docling is not None:
            try:
                return self._docling.check_installation()
            except Exception:
                return False
        if _DoclingParser is None:
            return False
        try:
            return _DoclingParser().check_installation()
        except Exception:
            return False

    def _check_simple(self) -> bool:
        """Check SimpleParser availability without raising."""
        if self._simple is not None:
            try:
                return self._simple.check_installation()
            except Exception:
                return False
        if _SimpleParser is None:
            return False
        try:
            return _SimpleParser().check_installation()
        except Exception:
            return False

    def _check_simple_for(self, ext: str) -> bool:
        """Check if SimpleParser can handle a specific extension."""
        if self._simple is not None:
            try:
                return self._simple.can_handle(ext)
            except Exception:
                return False
        if _SimpleParser is None:
            return False
        try:
            return _SimpleParser().can_handle(ext)
        except Exception:
            return False

    def get_routing_info(self) -> dict[str, Any]:
        """Return info about how file types are routed."""
        paddle_ok = self._check_paddle()
        docling_ok = self._check_docling()
        simple_ok = self._check_simple()
        return {
            "parser": self._mode,
            "paddle_installed": paddle_ok,
            "docling_installed": docling_ok,
            "simple_installed": simple_ok,
            "routing": {
                "ppstructure": {
                    "formats": sorted(
                        [".pdf"] + list(self.IMAGE_FORMATS) + list(self.TEXT_FORMATS)
                    ),
                    "installed": paddle_ok,
                    "install_command": 'pip install -e ".[paddle]"',
                    "capabilities": [
                        "layout_analysis", "table_recognition",
                        "formula_recognition", "chart_understanding",
                        "ocr", "reading_order",
                    ],
                },
                "docling": {
                    "formats": sorted(self.DOCLING_FORMATS),
                    "installed": docling_ok,
                    "install_command": 'pip install -e ".[docling]"',
                    "capabilities": [
                        "office_documents", "html", "layout_analysis",
                        "table_recognition", "image_extraction",
                    ],
                },
                "simple": {
                    "formats": sorted(self.SIMPLE_FALLBACK_FORMATS),
                    "installed": simple_ok,
                    "install_command": 'pip install -e ".[simple]"',
                    "capabilities": ["text_extraction"],
                },
                "text_direct": {
                    "formats": [".csv", ".md", ".txt"],
                    "installed": True,
                    "install_command": None,
                    "capabilities": ["direct_text_insert"],
                },
            },
        }
