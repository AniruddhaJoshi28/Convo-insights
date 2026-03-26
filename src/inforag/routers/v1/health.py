"""Health and configuration endpoints."""

import os

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from inforag.dependencies import get_rag_service
from inforag.models.health import (
    HealthResponse,
    ParserInfoResponse,
    ReadinessResponse,
    StorageBackendsResponse,
    VectorBackendsResponse,
)
from inforag.models.responses import error_responses
from inforag.services.rag_service import RAGService

router = APIRouter()


@router.get(
    "/health",
    summary="Health check",
    responses=error_responses(500),
)
async def health(rag: RAGService = Depends(get_rag_service)):
    """Liveness check: service status, parser, model connectivity."""
    return rag.get_health_info()


@router.get(
    "/health/ready",
    summary="Readiness probe",
    response_model=ReadinessResponse,
    responses=error_responses(500, 503),
)
async def readiness(rag: RAGService = Depends(get_rag_service)):
    """Readiness probe: returns 200 only when fully initialized."""
    if not rag.is_ready:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return {"status": "ready"}


@router.get(
    "/config",
    summary="Get configuration",
    responses=error_responses(500, 503),
)
async def get_config(rag: RAGService = Depends(get_rag_service)):
    """Return current system configuration (no secrets)."""
    return rag.get_config_info()


@router.get(
    "/config/parsers",
    summary="Get parser info",
    response_model=ParserInfoResponse,
    responses=error_responses(500, 503),
)
async def get_parsers(rag: RAGService = Depends(get_rag_service)):
    """Return parser installation status and routing rules."""
    from inforag.services.kb_manager import _normalize_parser_mode

    parser_mode = _normalize_parser_mode(rag.settings.parser)

    # VLM mode: parser info comes from kb_manager, not HybridParser
    if parser_mode == "vlm":
        return _get_vlm_parser_info()
    if parser_mode == "auto-vlm":
        return _get_auto_vlm_parser_info(rag.settings.auto_vlm_detection)

    if rag.rag and hasattr(rag.rag, "doc_parser"):
        parser = rag.rag.doc_parser
        if hasattr(parser, "get_routing_info"):
            return parser.get_routing_info()
    return {"parser": "unknown", "routing": {}}


def _get_vlm_parser_info() -> dict:
    """Return parser info for VLM mode."""
    try:
        import fitz  # noqa: F401
        pymupdf_installed = True
    except ImportError:
        pymupdf_installed = False

    # Check if text parser is available for Office doc fallback
    text_parser_installed = False
    try:
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="text")
        text_parser_installed = p.check_installation()
    except Exception:
        pass

    return {
        "parser": "vlm",
        "pymupdf_installed": pymupdf_installed,
        "text_parser_installed": text_parser_installed,
        "routing": {
            "vlm_extraction": {
                "formats": [".bmp", ".jpeg", ".jpg", ".pdf", ".png", ".tif", ".tiff"],
                "installed": pymupdf_installed,
                "install_command": 'pip install -e ".[vlm]"',
                "capabilities": [
                    "vision_text_extraction", "table_recognition",
                    "figure_description", "handwriting_ocr",
                ],
            },
            "text_fallback": {
                "formats": [".docx", ".pptx", ".xlsx"],
                "installed": text_parser_installed,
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


def _get_auto_vlm_parser_info(detection_mode: str = "embedded") -> dict:
    """Return parser info for auto-vlm mode."""
    try:
        import fitz  # noqa: F401
        pymupdf_installed = True
    except ImportError:
        pymupdf_installed = False

    pdfplumber_installed = False
    try:
        import pdfplumber  # noqa: F401
        pdfplumber_installed = True
    except ImportError:
        pass

    text_parser_installed = False
    try:
        from inforag.parser.hybrid_parser import HybridParser
        p = HybridParser(mode="text")
        text_parser_installed = p.check_installation()
    except Exception:
        pass

    return {
        "parser": "auto-vlm",
        "detection_mode": detection_mode,
        "pymupdf_installed": pymupdf_installed,
        "pdfplumber_installed": pdfplumber_installed,
        "text_parser_installed": text_parser_installed,
        "routing": {
            "auto_vlm_pdf": {
                "formats": [".pdf"],
                "installed": pymupdf_installed and pdfplumber_installed,
                "install_command": 'pip install -e ".[auto-vlm]"',
                "capabilities": [
                    "per_page_detection", "text_extraction", "table_extraction",
                    "vision_text_extraction", "figure_description",
                ],
                "description": (
                    "Text-only pages extracted via pdfplumber; "
                    "image pages rendered and extracted via VLM"
                ),
            },
            "vlm_extraction": {
                "formats": [".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"],
                "installed": True,
                "install_command": None,
                "capabilities": [
                    "vision_text_extraction", "table_recognition",
                    "figure_description",
                ],
            },
            "text_fallback": {
                "formats": [".docx", ".pptx", ".xlsx"],
                "installed": text_parser_installed,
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


@router.get(
    "/config/vector-backends",
    summary="List supported vector DB backends",
    response_model=VectorBackendsResponse,
    responses=error_responses(500),
)
async def get_vector_backends(rag: RAGService = Depends(get_rag_service)):
    """Return all supported vector DB backends and which one is active."""
    from inforag.vector_backends import VECTOR_BACKENDS

    current = rag.settings.vector_storage
    backends = []
    for class_name, info in VECTOR_BACKENDS.items():
        env_status = {var: os.environ.get(var) is not None for var in info.required_env_vars}
        backends.append({
            "name": info.name,
            "class_name": info.class_name,
            "active": class_name == current,
            "supports_native_metadata_filter": info.supports_native_metadata_filter,
            "required_env_vars": info.required_env_vars,
            "env_vars_configured": env_status,
            "optional_dependencies": info.optional_dependencies,
            "description": info.description,
        })
    return {"current_backend": current, "backends": backends}


@router.get(
    "/config/storage-backends",
    summary="List all storage backends (vector, graph, KV, doc_status)",
    response_model=StorageBackendsResponse,
    responses=error_responses(500),
)
async def get_storage_backends(rag: RAGService = Depends(get_rag_service)):
    """Return all 4 LightRAG storage dimensions with current selection and scaling readiness."""
    from inforag.storage_backends import get_all_storage_info

    return get_all_storage_info(
        vector_storage=rag.settings.vector_storage,
        graph_storage=rag.settings.graph_storage,
        kv_storage=rag.settings.kv_storage,
        doc_status_storage=rag.settings.doc_status_storage,
    )
