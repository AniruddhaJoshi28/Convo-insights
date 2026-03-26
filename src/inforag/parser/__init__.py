"""InfoRAG parsers — HybridParser, SimpleParser, and PP-StructureV3 wrapper.

Parser tiers (from lightest to heaviest):

1. Text direct insert — ``.txt``, ``.md``, ``.csv`` (no parser at all)
2. SimpleParser — pypdf / python-docx / python-pptx / openpyxl
3. Advanced — PaddleOCR PP-StructureV3 + Docling

Install::

    pip install -e ".[simple]"          # lightweight text extraction
    pip install -e ".[paddle]"          # PaddleOCR for PDFs / images
    pip install -e ".[docling]"         # Docling for Office / HTML
"""

from inforag.parser.hybrid_parser import HybridParser
from inforag.parser.simple_parser import SimpleParser

__all__ = ["HybridParser", "SimpleParser"]
