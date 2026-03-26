"""FastAPI dependency injection — RAG service singleton, KB manager, DB, and auth."""

import hmac
from typing import Optional

from fastapi import Depends, Header

from inforag.config import settings
from inforag.db.engine import Database
from inforag.exceptions import AuthenticationError, RAGNotInitializedError
from inforag.services.kb_manager import KnowledgebaseManager
from inforag.services.rag_service import RAGService

_rag_service: Optional[RAGService] = None
_kb_manager: Optional[KnowledgebaseManager] = None
_database: Optional[Database] = None


# --- Database ---


async def init_database() -> Database:
    """Initialize the database. Called during app lifespan."""
    global _database
    _database = Database()
    await _database.connect(settings.database_url)
    await _database.create_tables()
    return _database


async def shutdown_database() -> None:
    """Shutdown the database. Called during app lifespan."""
    global _database
    if _database is not None:
        await _database.disconnect()
        _database = None


def get_database() -> Database:
    """Dependency: get the initialized database."""
    if _database is None:
        raise RAGNotInitializedError()
    return _database


# --- RAG Service ---


async def init_rag_service() -> RAGService:
    """Initialize the global RAG service singleton. Called during app lifespan."""
    global _rag_service
    _rag_service = RAGService(settings)
    await _rag_service.initialize()
    return _rag_service


async def shutdown_rag_service() -> None:
    """Shutdown the RAG service. Called during app lifespan."""
    global _rag_service
    if _rag_service is not None:
        await _rag_service.shutdown()
        _rag_service = None


def get_rag_service() -> RAGService:
    """Dependency: get the initialized RAG service."""
    if _rag_service is None:
        raise RAGNotInitializedError()
    return _rag_service


# --- Knowledgebase Manager ---


async def init_kb_manager() -> KnowledgebaseManager:
    """Initialize the knowledgebase manager. Called during app lifespan."""
    global _kb_manager
    if _database is None:
        raise RuntimeError("Database must be initialized before KB manager.")
    _kb_manager = KnowledgebaseManager(settings, _database)
    await _kb_manager.initialize()
    return _kb_manager


async def shutdown_kb_manager() -> None:
    """Shutdown the knowledgebase manager. Called during app lifespan."""
    global _kb_manager
    if _kb_manager is not None:
        await _kb_manager.shutdown()
        _kb_manager = None


def get_kb_manager() -> KnowledgebaseManager:
    """Dependency: get the initialized knowledgebase manager."""
    if _kb_manager is None:
        raise RAGNotInitializedError()
    return _kb_manager


# --- Auth ---


def verify_api_key(x_api_key: Optional[str] = Header(None)) -> Optional[str]:
    """Dependency: verify API key if configured."""
    if not settings.api_key:
        return None  # No auth configured
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
        raise AuthenticationError()
    return x_api_key
