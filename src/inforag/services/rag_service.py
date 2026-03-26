"""Core RAG service — singleton wrapping RAGAnything with HybridParser.

This is a thin init/config/health wrapper. All document, query, and graph
operations live in KnowledgebaseManager (per-KB isolation).
"""

import asyncio
import logging
import time
from typing import Any, Optional

from raganything import RAGAnythingConfig
from inforag.middleware.custom_raganything import CustomRAGAnything as RAGAnything

from inforag.config import Settings
from inforag.parser.hybrid_parser import HybridParser

logger = logging.getLogger(__name__)


class RAGService:
    """Global RAG singleton — init, config, and health only.

    Document processing, queries, and graph operations are handled by
    KnowledgebaseManager on a per-KB basis.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.rag: Optional[RAGAnything] = None
        self._initialized = False
        self._start_time = time.time()

    async def initialize(self) -> None:
        """Initialize RAGAnything with HybridParser."""
        if self._initialized:
            return

        llm_model_func = self._create_llm_func()
        vision_model_func = self._create_vision_func()
        embedding_func = self._create_embedding_func()

        config = RAGAnythingConfig(
            working_dir=self.settings.working_dir,
            parser="docling",  # Initial parser, will be overridden
            parser_output_dir=self.settings.parser_output_dir,
        )

        self.rag = RAGAnything(
            llm_model_func=llm_model_func,
            vision_model_func=vision_model_func,
            embedding_func=embedding_func,
            config=config,
            lightrag_kwargs={
                "vector_storage": self.settings.vector_storage,
                "graph_storage": self.settings.graph_storage,
                "kv_storage": self.settings.kv_storage,
                "doc_status_storage": self.settings.doc_status_storage,
                "llm_model_name": self.settings.llm_model,
                "llm_model_kwargs": {
                    "api_key": self.settings.llm_api_key,
                    "base_url": self.settings.llm_api_base,
                },
            },
        )

        # Override with HybridParser using configured mode.
        # vlm and auto-vlm are handled by kb_manager, not HybridParser —
        # fall back to text parser for the global RAG instance.
        from inforag.services.kb_manager import _normalize_parser_mode

        parser_mode = _normalize_parser_mode(self.settings.parser)
        if parser_mode in ("vlm", "auto-vlm"):
            parser_mode = "text"
        self.rag.doc_parser = HybridParser(mode=parser_mode)

        # Skip parser installation check — we handle parser availability
        # separately at document processing time.
        self.rag._parser_installation_checked = True

        # Ensure LightRAG is initialized with retries for transient storage connection failures
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Recreate RAGAnything instance on each attempt if needed, 
                # but here we can just retry the internal initialization if it's the first time.
                # Actually, for the global singleton, it's safer to just retry the storage init.
                result = await self.rag._ensure_lightrag_initialized()
                if isinstance(result, dict) and not result.get("success", True):
                    raise RuntimeError(result.get("error", "unknown"))
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error("Failed to initialize RAG after %d attempts: %s", max_retries, e)
                    raise RuntimeError(f"Failed to initialize RAG: {e}")
                
                wait_time = 2**attempt
                logger.warning("RAG initialization attempt %d failed. Retrying in %ds... Error: %s", 
                               attempt + 1, wait_time, e)
                await asyncio.sleep(wait_time)

        self._initialized = True
        logger.info("RAGService initialized with HybridParser")

    async def shutdown(self) -> None:
        """Cleanup resources."""
        if self.rag:
            try:
                await self.rag.finalize_storages()
            except Exception as e:
                logger.warning("Error finalizing storages: %s", e)
        self._initialized = False

    @property
    def is_ready(self) -> bool:
        return self._initialized and self.rag is not None

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start_time

    # --- Config / Info ---

    def get_config_info(self) -> dict[str, Any]:
        """Get current configuration info (no secrets)."""
        info = {
            "version": "0.1.0",
            "parser": self.settings.parser,
            "working_dir": self.settings.working_dir,
            "llm_model": self.settings.llm_model,
            "vision_model": self.settings.vision_model,
            "embedding_model": self.settings.embedding_model,
            "embedding_dimensions": self.settings.embedding_dimensions,
            "vector_storage": self.settings.vector_storage,
            "graph_storage": self.settings.graph_storage,
            "kv_storage": self.settings.kv_storage,
            "doc_status_storage": self.settings.doc_status_storage,
        }
        if self.rag and hasattr(self.rag, "doc_parser"):
            parser = self.rag.doc_parser
            if hasattr(parser, "get_routing_info"):
                info["parser_routing"] = parser.get_routing_info()
        return info

    def get_health_info(self) -> dict[str, Any]:
        """Get health check info."""
        components = {
            "rag_engine": {"status": "ok" if self.is_ready else "unavailable"},
        }

        if self.rag and hasattr(self.rag, "doc_parser"):
            parser = self.rag.doc_parser
            components["parser"] = {
                "status": "ok" if parser.check_installation() else "unavailable",
                "type": self.settings.parser,
            }

        return {
            "status": "healthy" if self.is_ready else "unhealthy",
            "version": "0.1.0",
            "uptime_seconds": round(self.uptime_seconds, 1),
            "components": components,
        }

    # --- LLM/Embedding Factory Methods ---

    def _create_llm_func(self):
        """Create the LLM model function for RAGAnything."""
        from lightrag.llm.openai import openai_complete

        return openai_complete

    def _create_vision_func(self):
        """Create the vision model function for RAGAnything."""
        from lightrag.llm.openai import openai_complete_if_cache

        api_key = self.settings.vision_api_key or self.settings.llm_api_key
        base_url = self.settings.vision_api_base or self.settings.llm_api_base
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

    def _create_embedding_func(self):
        """Create the embedding function for RAGAnything."""
        from functools import partial

        from lightrag.llm.openai import openai_embed
        from lightrag.utils import EmbeddingFunc

        api_key = self.settings.embedding_api_key or self.settings.llm_api_key
        base_url = self.settings.embedding_api_base or self.settings.llm_api_base
        model = self.settings.embedding_model

        return EmbeddingFunc(
            embedding_dim=self.settings.embedding_dimensions,
            max_token_size=self.settings.embedding_max_tokens,
            func=partial(
                openai_embed.func,
                api_key=api_key,
                base_url=base_url,
                model=model,
            ),
        )
