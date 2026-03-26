"""Health and configuration response models."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service health/liveness information."""

    status: str = Field(..., description="Service status: 'healthy' or 'degraded'.")
    rag_initialized: bool = Field(default=False, description="Whether the RAG engine is initialized.")
    parser: Optional[str] = Field(default=None, description="Active parser name.")
    version: Optional[str] = Field(default=None, description="InfoRAG version string.")


class ReadinessResponse(BaseModel):
    """Service readiness probe result."""

    status: str = Field(..., description="'ready' when fully initialized, 'not_ready' otherwise.")


class ParserInfoResponse(BaseModel):
    """Parser installation status and routing rules."""

    parser: str = Field(..., description="Active parser mode: 'text', 'vlm', 'auto-vlm', or 'external-ocr'.")
    # text/external-ocr mode fields
    paddle_installed: bool = Field(default=False, description="Whether PaddleOCR/PPStructure is installed.")
    docling_installed: bool = Field(default=False, description="Whether Docling is installed.")
    simple_installed: bool = Field(default=False, description="Whether simple parser libs (pypdf, python-docx, etc.) are installed.")
    # vlm/auto-vlm mode fields
    pymupdf_installed: Optional[bool] = Field(default=None, description="Whether PyMuPDF (fitz) is installed (vlm/auto-vlm modes).")
    pdfplumber_installed: Optional[bool] = Field(default=None, description="Whether pdfplumber is installed (auto-vlm mode).")
    text_parser_installed: Optional[bool] = Field(default=None, description="Whether text parser fallback libs are installed (vlm/auto-vlm modes).")
    detection_mode: Optional[str] = Field(default=None, description="Auto-VLM image detection mode: 'embedded' or 'render' (auto-vlm only).")
    routing: dict[str, Any] = Field(default_factory=dict, description="File-type-to-parser routing rules.")


class VectorBackendItem(BaseModel):
    """A single vector DB backend description."""

    name: str = Field(..., description="Human-readable backend name.")
    class_name: str = Field(..., description="LightRAG storage class name.")
    active: bool = Field(default=False, description="Whether this backend is currently active.")
    supports_native_metadata_filter: bool = Field(default=False, description="Whether this backend supports native metadata filtering during vector search.")
    required_env_vars: list[str] = Field(default_factory=list, description="Environment variables required by this backend.")
    env_vars_configured: dict[str, bool] = Field(default_factory=dict, description="Whether each required env var is set.")
    optional_dependencies: list[str] = Field(default_factory=list, description="Python packages required for this backend.")
    description: str = Field(default="", description="Short description of the backend.")


class VectorBackendsResponse(BaseModel):
    """List of all supported vector DB backends."""

    current_backend: str = Field(..., description="Currently active backend class name.")
    backends: list[VectorBackendItem] = Field(default_factory=list, description="All supported backends.")


# --- Storage backends (all 4 dimensions) ---


class StorageBackendItem(BaseModel):
    """A single storage backend option within a dimension."""

    name: str = Field(..., description="Human-readable name.")
    class_name: str = Field(..., description="LightRAG class name.")
    is_local: bool = Field(..., description="File-based backend.")
    is_active: bool = Field(default=False, description="Currently active.")
    required_env_vars: list[str] = Field(
        default_factory=list, description="Required env vars.",
    )
    env_vars_configured: dict[str, bool] = Field(
        default_factory=dict, description="Env var status.",
    )
    description: str = Field(default="", description="Backend description.")


class StorageDimension(BaseModel):
    """Status of a single storage dimension."""

    active: str = Field(..., description="Active backend class name.")
    is_local: bool = Field(..., description="Active backend is file-based.")
    backends: list[StorageBackendItem] = Field(
        default_factory=list, description="Available backends.",
    )


class StorageBackendsResponse(BaseModel):
    """All 4 LightRAG storage dimensions with scaling readiness."""

    vector: StorageDimension = Field(..., description="Vector storage.")
    graph: StorageDimension = Field(..., description="Graph storage.")
    kv: StorageDimension = Field(..., description="Key-value storage.")
    doc_status: StorageDimension = Field(
        ..., description="Document status storage.",
    )
    all_remote: bool = Field(
        ..., description="All backends are remote.",
    )
    scaling_ready: bool = Field(
        ..., description="Safe for horizontal scaling.",
    )
