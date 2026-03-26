"""InfoRAG configuration via Pydantic Settings with .env support."""

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_model: str = "gpt-4o-mini"
    llm_api_base: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_max_tokens: int = 4096

    # Vision
    vision_model: str = "gpt-4o-mini"
    vision_api_base: str = "https://api.openai.com/v1"
    vision_api_key: str = ""

    # Embedding
    embedding_model: str = "text-embedding-3-small"
    embedding_api_base: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_dimensions: int = 1536
    embedding_max_tokens: int = 8192

    # Database
    database_url: str = "sqlite+aiosqlite:///./inforag.db"

    # Storage Backends (all 4 passed to LightRAG)
    vector_storage: str = "NanoVectorDBStorage"
    graph_storage: str = "NetworkXStorage"
    kv_storage: str = "JsonKVStorage"
    doc_status_storage: str = "JsonDocStatusStorage"

    # Storage
    working_dir: str = "./rag_storage"
    upload_dir: str = "./uploads"
    parser_output_dir: str = "./parser_output"
    kb_storage_dir: str = "./knowledgebases"

    # Parser mode: "text" (default), "vlm", "auto-vlm", or "external-ocr"
    # - text: lightweight text extraction (pypdf, python-docx, etc.)
    # - vlm: vision-language model extracts content from page images (requires PyMuPDF)
    # - auto-vlm: per-page hybrid — text pages use pdfplumber, image pages use VLM
    # - external-ocr: PaddleOCR + Docling (layout, OCR, formulas)
    # Aliases for backward compat: simple→text, advanced→external-ocr, auto→text
    parser: str = "text"

    # auto-vlm detection sub-mode: "embedded" (default) or "render"
    # - embedded: pdfplumber page.images — detects embedded raster images
    # - render: PyMuPDF get_images() + get_drawings() — also catches vector charts
    auto_vlm_detection: str = "embedded"

    # Upload limits
    max_upload_size_mb: int = 10  # Max single file upload size in MB
    max_batch_files: int = 50  # Max files per batch upload request
    max_concurrent_processing: int = 5  # Max concurrent doc processing tasks per KB
    max_loaded_kbs: int = 0  # Max loaded KB RAG instances in memory (0 = unlimited)

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1

    # Auth
    api_key: Optional[str] = None

    # Logging
    log_level: str = "INFO"

    def ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        for d in [self.working_dir, self.upload_dir, self.parser_output_dir, self.kb_storage_dir]:
            Path(d).mkdir(parents=True, exist_ok=True)


settings = Settings()
