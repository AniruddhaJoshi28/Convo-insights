"""Knowledgebase manager — manages multiple isolated RAGAnything instances.

All metadata is persisted in the relational database via repository layer.
KBInstance objects are cached in memory for RAGAnything runtime access.

Business logic is delegated to focused sub-managers:
  - DocumentManager  — document upload, processing, CRUD, VLM/auto-VLM
  - QueryManager     — query operations (single-KB and multi-KB)
  - GraphManager     — knowledge graph operations
  - MetadataManager  — metadata fields and document metadata
  - BatchManager     — batch upload and processing
"""

import asyncio
import collections
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from raganything import RAGAnythingConfig
from inforag.middleware.custom_raganything import CustomRAGAnything as RAGAnything

from inforag.config import Settings
from inforag.db.engine import Database
from inforag.db.repositories import KnowledgebaseRepository
from inforag.exceptions import (
    KnowledgebaseAlreadyExistsError,
    KnowledgebaseNotFoundError,
)
from inforag.parser.hybrid_parser import HybridParser
import inforag.storage  # noqa: F401 — triggers STORAGES registration for external adapters

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp",
    ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
    ".html", ".htm", ".xhtml",
    ".txt", ".md",
}

# Extensions that VLM parser can handle directly (PDF → page images, or raw images)
VLM_PDF_EXTENSIONS = {".pdf"}
VLM_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
VLM_SUPPORTED_EXTENSIONS = VLM_PDF_EXTENSIONS | VLM_IMAGE_EXTENSIONS

# Extensions where VLM mode falls back to simple parser
VLM_FALLBACK_EXTENSIONS = {".docx", ".pptx", ".xlsx"}

# VLM content extraction prompt
VLM_EXTRACTION_PROMPT = """You are a document content extractor. Extract ALL text and tables from this \
document page image with high fidelity.

Return a JSON object with this exact structure:
{
  "text_content": "Full text exactly as it appears, preserving paragraphs and headings...",
  "tables": [
    {"markdown": "| Col1 | Col2 |\\n|---|---|\\n| val | val |"}
  ]
}

Rules:
- Extract text verbatim — do not summarize or paraphrase
- Preserve paragraph structure and headings
- Convert tables to markdown format
- If the page contains figures or charts, describe them briefly inline: [Figure: ...]
- If the page is blank or unreadable, return {"text_content": "", "tables": []}
- Return ONLY valid JSON, no other text"""

# Max concurrent VLM API calls per extraction job
_VLM_CONCURRENCY = 3

# Parser mode aliases for backward compatibility
_PARSER_MODE_ALIASES: dict[str, str] = {
    "simple": "text",
    "advanced": "external-ocr",
    "hybrid": "external-ocr",
    "auto": "text",
}

# Canonical parser modes (after alias normalization)
_CANONICAL_PARSER_MODES = {"text", "vlm", "auto-vlm", "external-ocr"}

# Auto-VLM extension sets
AUTO_VLM_SUPPORTED_EXTENSIONS = VLM_SUPPORTED_EXTENSIONS  # PDF + images
AUTO_VLM_FALLBACK_EXTENSIONS = VLM_FALLBACK_EXTENSIONS    # .docx/.pptx/.xlsx

# Drawing count threshold for render-mode chart detection
_RENDER_DRAWING_THRESHOLD = 5


def _normalize_parser_mode(mode: str) -> str:
    """Normalize a parser mode string, resolving backward-compat aliases.

    Returns the canonical mode name (text, vlm, auto-vlm, external-ocr).
    """
    return _PARSER_MODE_ALIASES.get(mode, mode)


class KBInstance:
    """Runtime wrapper for a knowledgebase — holds the RAGAnything instance.

    Metadata (name, description, timestamps) lives in the database.
    This object caches only what's needed at runtime.
    """

    def __init__(self, kb_id: str, name: str, description: str,storage_type: str, base_dir: Path,
                 created_at: datetime, updated_at: datetime,
                 graph_enabled: bool = True,
                 max_concurrent_processing: int = 5,
                 llm_model: Optional[str] = None,
                 llm_api_base: Optional[str] = None,
                 llm_api_key: Optional[str] = None,
                 embedding_model: Optional[str] = None,
                 embedding_api_base: Optional[str] = None,
                 embedding_api_key: Optional[str] = None,
                 embedding_dimensions: Optional[int] = None,
                 embedding_max_tokens: Optional[int] = None):
        self.kb_id = kb_id
        self.name = name
        self.description = description
        self.storage_type = storage_type
        self.base_dir = base_dir
        self.created_at = created_at
        self.updated_at = updated_at
        self.graph_enabled = graph_enabled

        # Per-KB model overrides (None = use global env defaults)
        self.llm_model = llm_model
        self.llm_api_base = llm_api_base
        self.llm_api_key = llm_api_key
        self.embedding_model = embedding_model
        self.embedding_api_base = embedding_api_base
        self.embedding_api_key = embedding_api_key
        self.embedding_dimensions = embedding_dimensions
        self.embedding_max_tokens = embedding_max_tokens

        self.rag: Optional[RAGAnything] = None
        self._initialized = False
        self._processing_tasks: dict[str, asyncio.Task] = {}
        self._processing_semaphore = asyncio.Semaphore(max_concurrent_processing)
        self._graph_stats_cache: Optional[dict] = None
        self._graph_stats_cache_time: float = 0.0

    # Legacy compat property kept for tests
    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "id": self.kb_id,
            "name": self.name,
            "description": self.description,
            "graph_enabled": self.graph_enabled,
            "llm_model": self.llm_model,
            "llm_api_base": self.llm_api_base,
            "embedding_model": self.embedding_model,
            "embedding_api_base": self.embedding_api_base,
            "embedding_dimensions": self.embedding_dimensions,
            "embedding_max_tokens": self.embedding_max_tokens,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    @property
    def working_dir(self) -> Path:
        return self.base_dir / "rag_storage"

    @property
    def upload_dir(self) -> Path:
        return self.base_dir / "uploads"

    @property
    def parser_output_dir(self) -> Path:
        return self.base_dir / "parser_output"


class KnowledgebaseManager:
    """Manages multiple knowledgebases, each with an isolated RAGAnything instance.

    Metadata is persisted in the database. RAGAnything instances are cached in memory.
    Business logic is delegated to focused sub-managers.
    """

    def __init__(self, settings: Settings, database: Optional[Database] = None):
        self.settings = settings
        self._db = database
        self._kbs: dict[str, KBInstance] = {}
        self._shared_parser: Optional[Any] = None
        self._lock = asyncio.Lock()
        # LRU tracking for loaded KB RAG instances
        self._loaded_order: collections.OrderedDict[str, bool] = collections.OrderedDict()

        # Lazy-import sub-managers to avoid circular imports
        # (sub-managers import constants from this module at top level)
        from inforag.services.batch_manager import BatchManager
        from inforag.services.document_manager import DocumentManager
        from inforag.services.graph_manager import GraphManager
        from inforag.services.metadata_manager import MetadataManager
        from inforag.services.query_manager import QueryManager

        self._document = DocumentManager(self)
        self._query = QueryManager(self)
        self._graph = GraphManager(self)
        self._metadata = MetadataManager(self)
        self._batch = BatchManager(self)

    def _create_parser(self) -> HybridParser:
        """Create a HybridParser with the configured mode."""
        mode = _normalize_parser_mode(self.settings.parser)
        # vlm and auto-vlm are handled in kb_manager, not HybridParser;
        # fall back to text parser for the shared parser instance.
        if mode in ("vlm", "auto-vlm"):
            mode = "text"
        return HybridParser(mode=mode)

    def _get_vlm_fallback_parser(self) -> HybridParser:
        """Get a HybridParser in text mode for VLM/auto-vlm fallback on Office docs."""
        return HybridParser(mode="text")

    @property
    def kb_storage_dir(self) -> Path:
        return Path(self.settings.kb_storage_dir)

    # --- Session helper ---

    def _get_session(self):
        """Get a new DB session. Caller must use `async with` to manage it."""
        if self._db is None:
            raise RuntimeError("Database not available.")
        return self._db.get_session()

    # --- Initialization ---

    async def initialize(self) -> None:
        """Load existing KBs from database on startup."""
        self.kb_storage_dir.mkdir(parents=True, exist_ok=True)

        if self._db is not None:
            async with self._get_session() as session:
                repo = KnowledgebaseRepository(session)
                rows = await repo.list_all()
                for row in rows:
                    base_dir = self.kb_storage_dir / row.id
                    self._kbs[row.id] = KBInstance(
                        kb_id=row.id,
                        name=row.name,
                        description=row.description,
                        storage_type= row.storage_type,
                        base_dir=base_dir,
                        created_at=row.created_at,
                        updated_at=row.updated_at,
                        graph_enabled=row.graph_enabled,
                        max_concurrent_processing=self.settings.max_concurrent_processing,
                        llm_model=row.llm_model,
                        llm_api_base=row.llm_api_base,
                        llm_api_key=row.llm_api_key,
                        embedding_model=row.embedding_model,
                        embedding_api_base=row.embedding_api_base,
                        embedding_api_key=row.embedding_api_key,
                        embedding_dimensions=row.embedding_dimensions,
                        embedding_max_tokens=row.embedding_max_tokens,
                    )
                    logger.info("Loaded knowledgebase: %s (%s)", row.name, row.id)

    async def shutdown(self) -> None:
        """Shutdown all KB instances."""
        for kb_id, kb in self._kbs.items():
            # Snapshot task list to avoid dict-mutation during iteration
            tasks = list(kb._processing_tasks.items())
            for task_id, task in tasks:
                if not task.done():
                    task.cancel()
                    logger.info("Cancelled processing task %s in KB %s", task_id, kb_id)
            kb._processing_tasks.clear()
            if kb.rag:
                try:
                    await kb.rag.finalize_storages()
                except Exception as e:
                    logger.warning("Error finalizing KB %s: %s", kb_id, e)
            kb._initialized = False

    # --- ID generation (UUID-based for multi-pod safety) ---

    @staticmethod
    def _generate_id(prefix: str) -> str:
        """Generate a globally unique ID safe for multi-pod deployment."""
        return f"{prefix}-{uuid.uuid4().hex[:12]}"

    def _generate_kb_id(self, name: str) -> str:
        return self._generate_id("kb")

    def _generate_doc_id(self, filename: str) -> str:
        return self._generate_id("doc")

    def _generate_batch_id(self) -> str:
        return self._generate_id("batch")

    def _generate_field_id(self, name: str) -> str:
        return self._generate_id("mf")

    # --- RAG initialization ---

    def _touch_kb(self, kb_id: str) -> None:
        """Mark a KB as recently used (move to end of LRU order)."""
        if kb_id in self._loaded_order:
            self._loaded_order.move_to_end(kb_id)

    async def _evict_lru_kb(self) -> None:
        """Evict the least recently used KB that has no active processing tasks.

        Called before initializing a new KB when at capacity.
        """
        for kb_id in list(self._loaded_order):
            kb = self._kbs.get(kb_id)
            if kb is None:
                self._loaded_order.pop(kb_id, None)
                continue
            # Skip KBs with active processing tasks
            active = [t for t in kb._processing_tasks.values() if not t.done()]
            if active:
                continue
            # Evict this KB's RAG instance
            logger.info("Evicting KB RAG instance: %s (%s)", kb.name, kb_id)
            if kb.rag is not None:
                try:
                    await kb.rag.finalize_storages()
                except Exception:
                    pass
            kb.rag = None
            kb._initialized = False
            kb._graph_stats_cache = None
            self._loaded_order.pop(kb_id, None)
            return

    async def _ensure_rag_initialized(self, kb: KBInstance) -> None:
        """Lazily initialize the RAGAnything instance for a KB."""
        if kb._initialized:
            self._touch_kb(kb.kb_id)
            return

        async with self._lock:
            if kb._initialized:
                self._touch_kb(kb.kb_id)
                return

            # Evict LRU KB if at capacity
            max_loaded = self.settings.max_loaded_kbs
            if max_loaded > 0 and len(self._loaded_order) >= max_loaded:
                await self._evict_lru_kb()

            kb.working_dir.mkdir(parents=True, exist_ok=True)
            kb.upload_dir.mkdir(parents=True, exist_ok=True)
            kb.parser_output_dir.mkdir(parents=True, exist_ok=True)

            llm_func = self._create_llm_func()
            vision_func = self._create_vision_func(kb)
            embed_func = self._create_embedding_func(kb)

            # Resolve per-KB model overrides (fall back to global settings)
            effective_llm_model = kb.llm_model or self.settings.llm_model
            effective_llm_api_key = kb.llm_api_key or self.settings.llm_api_key
            effective_llm_api_base = kb.llm_api_base or self.settings.llm_api_base

            config = RAGAnythingConfig(
                working_dir=str(kb.working_dir),
                parser="docling",
                parser_output_dir=str(kb.parser_output_dir),
            )

            kb.rag = RAGAnything(
                llm_model_func=llm_func,
                vision_model_func=vision_func,
                embedding_func=embed_func,
                config=config,
                lightrag_kwargs={
                    "vector_storage": self.settings.vector_storage,
                    "graph_storage": self.settings.graph_storage,
                    "kv_storage": self.settings.kv_storage,
                    "doc_status_storage": self.settings.doc_status_storage,
                    "llm_model_name": effective_llm_model,
                    "llm_model_kwargs": {
                        "api_key": effective_llm_api_key,
                        "base_url": effective_llm_api_base,
                    },
                },
            )

            if self._shared_parser is None:
                self._shared_parser = self._create_parser()
            kb.rag.doc_parser = self._shared_parser

            # Skip RAGAnything's parser installation check — we handle parser
            # availability separately at document processing time.  This lets
            # LightRAG initialize even when no parser is installed (needed for
            # text-only operations like ainsert and aquery).
            kb.rag._parser_installation_checked = True

            result = await kb.rag._ensure_lightrag_initialized()
            if isinstance(result, dict) and not result.get("success", True):
                raise RuntimeError(
                    f"Failed to initialize RAG for KB {kb.kb_id}: {result.get('error', 'unknown')}"
                )

            # Disable graph extraction if KB has graph_enabled=False
            if not kb.graph_enabled:
                self._disable_graph_extraction(kb)

            kb._initialized = True
            self._loaded_order[kb.kb_id] = True
            logger.info("Initialized RAG for KB: %s (graph_enabled=%s)", kb.kb_id, kb.graph_enabled)

    # --- Graph extraction control ---

    def _disable_graph_extraction(self, kb: KBInstance) -> None:
        """Disable graph extraction for a KB with graph_enabled=False.

        Two layers:
        1. NullGraphStorage — replaces the graph storage instance so any writes
           are no-ops and reads return empty.  Uses LightRAG's public
           BaseGraphStorage interface (stable across versions).
        2. Instance patch on ``_process_extract_entities`` — skips entity
           extraction LLM calls entirely.  Guarded by hasattr; if LightRAG
           internals change, we fall back to layer 1 alone (graph writes
           go nowhere but LLM calls still run).
        """
        from inforag.storage.null_graph import NullGraphStorage

        lightrag = kb.rag.lightrag
        original_graph = lightrag.chunk_entity_relation_graph

        # Layer 1: Swap graph storage with NullGraphStorage
        null_graph = NullGraphStorage(
            namespace=original_graph.namespace,
            workspace=original_graph.workspace,
            global_config=original_graph.global_config,
            embedding_func=original_graph.embedding_func,
        )
        lightrag.chunk_entity_relation_graph = null_graph

        # Layer 2: Patch entity extraction to skip LLM calls
        if hasattr(lightrag, "_process_extract_entities"):
            async def _noop_extract(chunk, pipeline_status=None, pipeline_status_lock=None):
                return []

            lightrag._process_extract_entities = _noop_extract
            logger.info(
                "KB %s: graph extraction disabled (NullGraphStorage + extraction bypass)",
                kb.kb_id,
            )
        else:
            logger.warning(
                "KB %s: graph extraction partially disabled — NullGraphStorage active "
                "but _process_extract_entities not found on LightRAG. "
                "Graph writes will be no-ops but entity extraction LLM calls may still run.",
                kb.kb_id,
            )

    # --- KB CRUD ---

    async def create_kb(
        self,
        name: str,
        description: str = "",
        storage_type : str = "",
        graph_enabled: bool = True,
        llm_model: Optional[str] = None,
        llm_api_base: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embedding_api_base: Optional[str] = None,
        embedding_api_key: Optional[str] = None,
        embedding_dimensions: Optional[int] = None,
        embedding_max_tokens: Optional[int] = None,
    ) -> KBInstance:
        """Create a new knowledgebase."""
        # Check duplicate name — in-memory for speed, DB enforces at repo level too
        for kb in self._kbs.values():
            if kb.name.lower() == name.lower():
                raise KnowledgebaseAlreadyExistsError(name)

        kb_id = self._generate_kb_id(name)
        base_dir = self.kb_storage_dir / kb_id
        base_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now(timezone.utc)

        # Persist to DB
        if self._db is not None:
            async with self._get_session() as session:
                repo = KnowledgebaseRepository(session)
                await repo.create(
                    id=kb_id, name=name, description=description,
                    storage_type = storage_type,
                    graph_enabled=graph_enabled,
                    llm_model=llm_model, llm_api_base=llm_api_base, llm_api_key=llm_api_key,
                    embedding_model=embedding_model, embedding_api_base=embedding_api_base,
                    embedding_api_key=embedding_api_key, embedding_dimensions=embedding_dimensions,
                    embedding_max_tokens=embedding_max_tokens,
                )
                await session.commit()

        kb = KBInstance(
            kb_id=kb_id, name=name, description=description,
            storage_type= storage_type ,
            base_dir=base_dir, created_at=now, updated_at=now,
            graph_enabled=graph_enabled,
            max_concurrent_processing=self.settings.max_concurrent_processing,
            llm_model=llm_model, llm_api_base=llm_api_base, llm_api_key=llm_api_key,
            embedding_model=embedding_model, embedding_api_base=embedding_api_base,
            embedding_api_key=embedding_api_key, embedding_dimensions=embedding_dimensions,
            embedding_max_tokens=embedding_max_tokens,
        )
        self._kbs[kb_id] = kb

        logger.info("Created knowledgebase: %s (%s)", name, kb_id)
        return kb

    def get_kb(self, kb_id: str) -> KBInstance:
        """Get a KB by ID. Raises KnowledgebaseNotFoundError if not found."""
        kb = self._kbs.get(kb_id)
        if kb is None:
            raise KnowledgebaseNotFoundError(kb_id)
        return kb

    def list_kbs(self) -> list[KBInstance]:
        """List all knowledgebases."""
        return list(self._kbs.values())

    async def update_kb(self, kb_id: str, **kwargs) -> KBInstance:
        """Update KB metadata and model configuration.

        Accepts: name, description, llm_model, llm_api_base, llm_api_key,
        embedding_model, embedding_api_base, embedding_api_key,
        embedding_dimensions, embedding_max_tokens.
        """
        kb = self.get_kb(kb_id)

        name = kwargs.get("name")
        if name is not None:
            for other in self._kbs.values():
                if other.kb_id != kb_id and other.name.lower() == name.lower():
                    raise KnowledgebaseAlreadyExistsError(name)

        # Build DB update fields
        _ALLOWED_FIELDS = {
            "name", "description",
            "llm_model", "llm_api_base", "llm_api_key",
            "embedding_model", "embedding_api_base", "embedding_api_key",
            "embedding_dimensions", "embedding_max_tokens",
        }
        fields: dict[str, Any] = {k: v for k, v in kwargs.items() if k in _ALLOWED_FIELDS and v is not None}

        if self._db is not None and fields:
            async with self._get_session() as session:
                repo = KnowledgebaseRepository(session)
                await repo.update(kb_id, **fields)
                await session.commit()

        # Update in-memory cache
        for key, value in fields.items():
            if hasattr(kb, key):
                setattr(kb, key, value)

        # Check if model config changed — if so, force re-initialization
        _MODEL_FIELDS = {
            "llm_model", "llm_api_base", "llm_api_key",
            "embedding_model", "embedding_api_base", "embedding_api_key",
            "embedding_dimensions", "embedding_max_tokens",
        }
        if fields.keys() & _MODEL_FIELDS and kb._initialized:
            logger.info("KB %s: model config changed, marking for re-initialization", kb_id)
            if kb.rag is not None:
                try:
                    await kb.rag.finalize_storages()
                except Exception:
                    pass
            kb.rag = None
            kb._initialized = False
            self._loaded_order.pop(kb_id, None)

        kb.updated_at = datetime.now(timezone.utc)
        return kb

    async def delete_kb(self, kb_id: str) -> None:
        """Delete a KB and all its data."""
        kb = self.get_kb(kb_id)

        # Snapshot task list to avoid dict-mutation during iteration
        tasks = list(kb._processing_tasks.items())
        for task_id, task in tasks:
            if not task.done():
                task.cancel()
        kb._processing_tasks.clear()

        if kb.rag:
            try:
                await kb.rag.finalize_storages()
            except Exception as e:
                logger.warning("Error finalizing KB %s: %s", kb_id, e)

        # Delete from DB (cascade removes documents and batches)
        if self._db is not None:
            async with self._get_session() as session:
                repo = KnowledgebaseRepository(session)
                await repo.delete(kb_id)
                await session.commit()

        del self._kbs[kb_id]
        self._loaded_order.pop(kb_id, None)

        if kb.base_dir.exists():
            shutil.rmtree(kb.base_dir, ignore_errors=True)

        logger.info("Deleted knowledgebase: %s", kb_id)

    # --- LLM/Embedding Factory Methods ---

    def _create_llm_func(self):
        from lightrag.llm.openai import openai_complete

        # LightRAG's openai_complete reads model name from hashing_kv.global_config
        # and api_key/base_url from kwargs (passed via llm_model_kwargs).
        # We configure those via lightrag_kwargs in _ensure_rag_initialized().
        return openai_complete

    def _create_vision_func(self, kb: Optional[KBInstance] = None):
        from lightrag.llm.openai import openai_complete_if_cache

        # Vision uses KB's LLM overrides as fallback (vision is typically same provider as LLM)
        kb_llm_key = kb.llm_api_key if kb else None
        kb_llm_base = kb.llm_api_base if kb else None

        api_key = kb_llm_key or self.settings.vision_api_key or self.settings.llm_api_key
        base_url = kb_llm_base or self.settings.vision_api_base or self.settings.llm_api_base
        model = self.settings.vision_model

        async def vision_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            # Prefer conversation_history if provided (from LightRAG), fallback to history_messages
            history = kwargs.pop("conversation_history", history_messages)

            kwargs.pop("model", None)
            kwargs.pop("api_key", None)
            kwargs.pop("base_url", None)
            kwargs.pop("hashing_kv", None)
            return await openai_complete_if_cache(
                model, prompt, system_prompt=system_prompt,
                history_messages=history or [],
                api_key=api_key, base_url=base_url, **kwargs,
            )
        return vision_func

    def _create_embedding_func(self, kb: Optional[KBInstance] = None):
        from functools import partial

        from lightrag.llm.openai import openai_embed
        from lightrag.utils import EmbeddingFunc

        # Resolve per-KB embedding overrides (fall back to global settings)
        kb_embed_key = kb.embedding_api_key if kb else None
        kb_embed_base = kb.embedding_api_base if kb else None
        kb_embed_model = kb.embedding_model if kb else None
        kb_embed_dim = kb.embedding_dimensions if kb else None
        kb_embed_tokens = kb.embedding_max_tokens if kb else None

        api_key = kb_embed_key or self.settings.embedding_api_key or self.settings.llm_api_key
        base_url = kb_embed_base or self.settings.embedding_api_base or self.settings.llm_api_base
        model = kb_embed_model or self.settings.embedding_model

        return EmbeddingFunc(
            embedding_dim=kb_embed_dim or self.settings.embedding_dimensions,
            max_token_size=kb_embed_tokens or self.settings.embedding_max_tokens,
            func=partial(
                openai_embed.func,
                api_key=api_key,
                base_url=base_url,
                model=model,
            ),
        )

    # =========================================================================
    # Forwarding methods — delegate to sub-managers for backward compatibility.
    # All routers, tests, and external callers continue to use these methods
    # on KnowledgebaseManager without any changes.
    # =========================================================================

    # --- Document Operations (→ DocumentManager) ---

    async def get_document_count(self, kb: KBInstance) -> int:
        return await self._document.get_document_count(kb)

    async def save_upload(self, kb: KBInstance, filename: str, content: bytes,
                          batch_id: str | None = None, chunking_mode: str = "general",
                          metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return await self._document.save_upload(kb, filename, content, batch_id=batch_id, chunking_mode=chunking_mode, metadata=metadata)

    async def process_document(self, kb: KBInstance, doc_id: str, file_path: str,storage_type: str, parse_method: str = "auto") -> None:
        return await self._document.process_document(kb, doc_id, file_path,storage_type, parse_method)

    def start_processing(self, kb: KBInstance, doc_id: str, file_path: str,storage_type :str, parse_method: str = "auto") -> None:
        return self._document.start_processing(kb, doc_id, file_path,storage_type, parse_method)

    async def get_document_status(self, kb: KBInstance, doc_id: str) -> dict[str, Any]:
        return await self._document.get_document_status(kb, doc_id)

    async def list_documents(self, kb: KBInstance, status: str | None = None, enabled: bool | None = None,
                             search: str | None = None, sort_by: str = "created_at", sort_order: str = "desc",
                             page: int = 1, page_size: int = 20) -> tuple[list[dict[str, Any]], int]:
        return await self._document.list_documents(kb, status=status, enabled=enabled, search=search,
                                                   sort_by=sort_by, sort_order=sort_order, page=page, page_size=page_size)

    async def update_document(self, kb: KBInstance, doc_id: str, **fields) -> dict[str, Any]:
        return await self._document.update_document(kb, doc_id, **fields)

    async def bulk_document_action(self, kb: KBInstance, doc_ids: list[str], action: str) -> dict[str, Any]:
        return await self._document.bulk_document_action(kb, doc_ids, action)

    async def get_kb_stats(self, kb: KBInstance) -> dict[str, Any]:
        return await self._document.get_kb_stats(kb)

    async def delete_document(self, kb: KBInstance, doc_id: str) -> None:
        return await self._document.delete_document(kb, doc_id)

    async def insert_text(self, kb: KBInstance, text: str, metadata: dict[str, Any] | None = None) -> str:
        return await self._document.insert_text(kb, text, metadata=metadata)

    # --- Query Operations (→ QueryManager) ---

    async def query(self, kb: KBInstance, query_text: str, mode: str = "mix",
                    metadata_filters: list[dict] | None = None, **kwargs) -> dict:
        return await self._query.query(kb, query_text, mode, metadata_filters, **kwargs)

    async def query_stream(self, kb: KBInstance, query_text: str, mode: str = "mix",
                           metadata_filters: list[dict] | None = None, **kwargs):
        async for chunk in self._query.query_stream(kb, query_text, mode, metadata_filters, **kwargs):
            yield chunk

    async def query_context_only(self, kb: KBInstance, query_text: str, mode: str = "mix",
                                 metadata_filters: list[dict] | None = None, **kwargs) -> dict:
        return await self._query.query_context_only(kb, query_text, mode, metadata_filters, **kwargs)

    async def query_multimodal(self, kb: KBInstance, query_text: str, multimodal_content: list[dict],
                               mode: str = "mix", metadata_filters: list[dict] | None = None, **kwargs) -> dict:
        return await self._query.query_multimodal(kb, query_text, multimodal_content, mode, metadata_filters, **kwargs)

    async def query_vlm(self, kb: KBInstance, query_text: str, mode: str = "mix",
                        metadata_filters: list[dict] | None = None, **kwargs) -> dict:
        return await self._query.query_vlm(kb, query_text, mode, metadata_filters, **kwargs)

    async def query_multi(self, kb_ids: list[str], query_text: str, mode: str = "mix",
                          merge_prompt: Optional[str] = None, **kwargs) -> dict[str, Any]:
        return await self._query.query_multi(kb_ids, query_text, mode, merge_prompt, **kwargs)

    # --- Graph Operations (→ GraphManager) ---

    async def get_graph_stats(self, kb: KBInstance) -> dict[str, Any]:
        return await self._graph.get_graph_stats(kb)

    async def get_graph_data(self, kb: KBInstance, max_nodes: int = 1000) -> dict[str, Any]:
        return await self._graph.get_graph_data(kb, max_nodes)

    async def get_entity(self, kb: KBInstance, entity_name: str) -> Optional[dict[str, Any]]:
        return await self._graph.get_entity(kb, entity_name)

    async def entity_exists(self, kb: KBInstance, entity_name: str) -> bool:
        return await self._graph.entity_exists(kb, entity_name)

    async def get_graph_labels(self, kb: KBInstance) -> list[str]:
        return await self._graph.get_graph_labels(kb)

    async def get_popular_labels(self, kb: KBInstance, limit: int = 20) -> list[dict[str, Any]]:
        return await self._graph.get_popular_labels(kb, limit)

    # --- Metadata Operations (→ MetadataManager) ---

    async def create_metadata_field(self, kb: KBInstance, name: str, field_type: str) -> dict[str, Any]:
        return await self._metadata.create_metadata_field(kb, name, field_type)

    async def list_metadata_fields(self, kb: KBInstance) -> list[dict[str, Any]]:
        return await self._metadata.list_metadata_fields(kb)

    async def update_metadata_field(self, kb: KBInstance, field_id: str, name: str) -> dict[str, Any]:
        return await self._metadata.update_metadata_field(kb, field_id, name)

    async def delete_metadata_field(self, kb: KBInstance, field_id: str) -> None:
        return await self._metadata.delete_metadata_field(kb, field_id)

    async def set_document_metadata(self, kb: KBInstance, doc_id: str, metadata_list: list[dict]) -> dict[str, Any]:
        return await self._metadata.set_document_metadata(kb, doc_id, metadata_list)

    async def get_document_metadata(self, kb: KBInstance, doc_id: str) -> dict[str, Any]:
        return await self._metadata.get_document_metadata(kb, doc_id)

    async def batch_set_metadata(self, kb: KBInstance, doc_ids: list[str], metadata_list: list[dict]) -> dict[str, Any]:
        return await self._metadata.batch_set_metadata(kb, doc_ids, metadata_list)

    async def filter_documents_by_metadata(self, kb: KBInstance, filters: list[dict]) -> list[str]:
        return await self._metadata.filter_documents_by_metadata(kb, filters)

    # --- Batch Operations (→ BatchManager) ---

    async def create_batch_upload(self, kb: KBInstance, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        return await self._batch.create_batch_upload(kb, files)

    def get_batch(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        return self._batch.get_batch(kb, batch_id)

    async def get_batch_async(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        return await self._batch.get_batch_async(kb, batch_id)

    async def list_batches(self, kb: KBInstance) -> list[dict[str, Any]]:
        return await self._batch.list_batches(kb)

    async def process_batch(self, kb: KBInstance, batch_id: str, parse_method: str = "auto") -> dict[str, Any]:
        return await self._batch.process_batch(kb, batch_id, parse_method)

    async def get_batch_status(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        return await self._batch.get_batch_status(kb, batch_id)

    # --- Backward compatibility: DEFAULT_MERGE_PROMPT ---

    @property
    def DEFAULT_MERGE_PROMPT(self) -> str:
        from inforag.services.query_manager import DEFAULT_MERGE_PROMPT
        return DEFAULT_MERGE_PROMPT
