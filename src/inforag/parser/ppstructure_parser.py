"""PP-StructureV3 parser — wraps PaddleOCR's document parsing pipeline.

Uses PP-StructureV3 for full layout analysis, table recognition, formula detection,
and structured output from PDFs and images. This replaces RAG-Anything's basic
PaddleOCR integration which only used plain OCR.
"""

import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

from raganything.parser import Parser

logger = logging.getLogger(__name__)


class PPStructureV3Parser(Parser):
    """Parser using PaddleOCR PP-StructureV3 for PDFs and images.

    PP-StructureV3 provides:
    - Layout detection (20 categories)
    - Table structure recognition (SLANeXt)
    - Formula recognition (PP-FormulaNet)
    - Chart-to-table extraction (PP-Chart2Table)
    - Multi-column reading order recovery
    - Markdown/JSON structured output
    """

    def __init__(self) -> None:
        super().__init__()
        self._pipeline = None

    def _get_pipeline(self):
        """Lazily initialize PP-StructureV3 pipeline."""
        if self._pipeline is None:
            try:
                from paddlex import create_pipeline

                self._pipeline = create_pipeline("PP-StructureV3")
                logger.info("PP-StructureV3 pipeline initialized")
            except ImportError:
                logger.warning(
                    "paddlex not installed. Install with: pip install paddlex>=3.0.0"
                )
                raise
        return self._pipeline

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse PDF using PP-StructureV3 pipeline."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        output_dir = output_dir or str(pdf_path.parent / "ppstructure_output")
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        return self._run_pipeline(str(pdf_path), output_dir)

    def parse_image(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse standalone image using PP-StructureV3 pipeline."""
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        output_dir = output_dir or str(image_path.parent / "ppstructure_output")
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        return self._run_pipeline(str(image_path), output_dir)

    def parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Route to appropriate method based on file extension."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext == ".pdf":
            return self.parse_pdf(file_path, output_dir, method, lang, **kwargs)
        if ext in self.IMAGE_FORMATS:
            return self.parse_image(file_path, output_dir, lang=lang, **kwargs)
        if ext in self.TEXT_FORMATS:
            pdf_path = self.convert_text_to_pdf(file_path, output_dir)
            return self.parse_pdf(pdf_path, output_dir, method, lang, **kwargs)

        raise ValueError(
            f"Unsupported file format: {ext}. "
            f"PPStructureV3Parser supports PDF and image formats."
        )

    def check_installation(self) -> bool:
        """Check if paddlex and PP-StructureV3 are available."""
        try:
            import paddlex  # noqa: F401

            return True
        except ImportError:
            return False

    def _run_pipeline(self, input_path: str, output_dir: str) -> list[dict[str, Any]]:
        """Run PP-StructureV3 pipeline and convert output to content list format."""
        pipeline = self._get_pipeline()

        output = pipeline.predict(input_path, use_doc_orientation_classify=False)

        content_list = []
        page_idx = 0

        for result in output:
            # PP-StructureV3 returns structured results per page
            if hasattr(result, "save_to_json"):
                json_path = Path(output_dir) / f"page_{page_idx}.json"
                result.save_to_json(str(json_path))

            if hasattr(result, "save_to_markdown"):
                md_path = Path(output_dir) / f"page_{page_idx}.md"
                result.save_to_markdown(str(md_path))

            # Convert PP-StructureV3 result to RAG-Anything content list format
            page_items = self._convert_result_to_content_list(result, page_idx, output_dir)
            content_list.extend(page_items)
            page_idx += 1

        if not content_list:
            logger.warning("No content extracted from %s", input_path)

        return content_list

    def _convert_result_to_content_list(
        self, result, page_idx: int, output_dir: str
    ) -> list[dict[str, Any]]:
        """Convert a PP-StructureV3 page result to RAG-Anything content list format."""
        items = []

        # Try to access structured data from the result
        if hasattr(result, "json"):
            data = result.json if isinstance(result.json, dict) else {}
        elif hasattr(result, "to_dict"):
            data = result.to_dict()
        else:
            # Fallback: extract markdown text
            md_text = ""
            if hasattr(result, "save_to_markdown"):
                with tempfile.NamedTemporaryFile(suffix=".md", delete=False, mode="w") as f:
                    tmp = f.name
                result.save_to_markdown(tmp)
                md_text = Path(tmp).read_text(encoding="utf-8")
                Path(tmp).unlink(missing_ok=True)
            if md_text.strip():
                items.append({"type": "text", "text": md_text, "page_idx": page_idx})
            return items

        # PP-StructureV3 V2 format: data["res"]["parsing_res_list"]
        # Each block has: block_label, block_content, block_bbox, block_id, block_order
        res = data.get("res", data)
        if isinstance(res, dict):
            layout_elements = (
                res.get("parsing_res_list")
                or res.get("layout_elements")
                or []
            )
        elif isinstance(res, list):
            layout_elements = res
        else:
            layout_elements = []

        if isinstance(layout_elements, list):
            for elem in layout_elements:
                item = self._convert_element(elem, page_idx, output_dir)
                if item:
                    items.append(item)

        # If no structured elements, fall back to markdown text
        if not items:
            md_text = getattr(result, "markdown", None)
            if md_text and isinstance(md_text, str) and md_text.strip():
                items.append({"type": "text", "text": md_text.strip(), "page_idx": page_idx})
            else:
                text = data.get("markdown", data.get("text", ""))
                if text and text.strip():
                    items.append({"type": "text", "text": text.strip(), "page_idx": page_idx})

        return items

    def _convert_element(
        self, elem: dict, page_idx: int, output_dir: str
    ) -> Optional[dict[str, Any]]:
        """Convert a single layout element to content list item."""
        # V2 uses block_label/block_content; V1 used type/text or label/content
        elem_type = elem.get("block_label", elem.get("type", elem.get("label", ""))).lower()
        text = elem.get("block_content", elem.get("text", elem.get("content", "")))

        # Text-like elements
        if elem_type in (
            "text", "title", "doc_title", "paragraph_title", "reference",
            "abstract", "footnote", "header", "footer", "aside_text",
            "reference_content", "algorithm", "number",
        ):
            if text and text.strip():
                return {"type": "text", "text": text.strip(), "page_idx": page_idx}

        # Table
        elif elem_type == "table":
            table_body = elem.get("html", elem.get("markdown", text))
            return {
                "type": "table",
                "table_body": table_body or "",
                "table_caption": [elem.get("caption", "")],
                "table_footnote": [],
                "img_path": elem.get("img_path", ""),
                "page_idx": page_idx,
            }

        # Formula/equation
        elif elem_type in ("formula", "equation"):
            latex = elem.get("latex", elem.get("content", text))
            return {
                "type": "equation",
                "latex": latex or "",
                "text": text or "",
                "text_format": "latex",
                "page_idx": page_idx,
            }

        # Image/figure
        elif elem_type in ("image", "figure", "picture", "chart"):
            img_path = elem.get("img_path", "")
            if img_path and not Path(img_path).is_absolute():
                img_path = str(Path(output_dir) / img_path)
            return {
                "type": "image",
                "img_path": img_path,
                "image_caption": [elem.get("caption", "")],
                "image_footnote": [],
                "page_idx": page_idx,
            }

        # Fallback: treat as text if content exists
        elif text and text.strip():
            return {"type": "text", "text": text.strip(), "page_idx": page_idx}

        return None
