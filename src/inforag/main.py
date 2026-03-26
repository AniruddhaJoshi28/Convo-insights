"""InfoRAG FastAPI application."""

import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from inforag import __version__
from inforag.config import settings
from inforag.dependencies import (
    init_database,
    init_kb_manager,
    init_rag_service,
    shutdown_database,
    shutdown_kb_manager,
    shutdown_rag_service,
)
from inforag.bootstrap_storages import *
from inforag.exceptions import register_exception_handlers
from inforag.middleware.request_id import RequestIdMiddleware
from inforag.routers.v1 import router as v1_router

logger = logging.getLogger("inforag")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialize RAG engine. Shutdown: cleanup."""
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
    settings.ensure_directories()
    try:
        # Import from your app (ensure app/ is on PYTHONPATH)
        from inforag.bootstrap_storages import bootstrap_storage_registry
        bootstrap_storage_registry()
        logger.info("Custom storage registry bootstrap completed.")
    except Exception as e:
        logger.exception("Storage bootstrap failed (continuing): %s", e)
    logger.info("Initializing InfoRAG v%s...", __version__)
    await init_database()
    rag_service = await init_rag_service()
    kb_manager = await init_kb_manager()
    # Log vector backend
    from inforag.vector_backends import get_backend_info
    backend_info = get_backend_info(settings.vector_storage)
    if backend_info:
        logger.info("Vector storage backend: %s (%s)", backend_info.name, backend_info.class_name)
        missing_vars = [v for v in backend_info.required_env_vars if not os.environ.get(v)]
        if missing_vars:
            logger.warning("Vector backend '%s' expects env vars that are not set: %s", backend_info.name, ", ".join(missing_vars))
    else:
        logger.warning("Unknown vector_storage '%s'. Using LightRAG default.", settings.vector_storage)

    logger.info("InfoRAG ready. Parser: %s, KBs loaded: %d", settings.parser, len(kb_manager.list_kbs()))
    yield
    logger.info("Shutting down InfoRAG...")
    await shutdown_kb_manager()
    await shutdown_rag_service()
    await shutdown_database()


def create_app() -> FastAPI:
    app = FastAPI(
        title="InfoRAG",
        description="Enterprise-grade multimodal RAG solution",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Middleware
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Exception handlers
    register_exception_handlers(app)

    # Routers
    app.include_router(v1_router, prefix="/api/v1")

    return app


app = create_app()


def run():
    """Entry point for `inforag` CLI command."""
    uvicorn.run(
        "inforag.main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers,
        reload=False,
    )


if __name__ == "__main__":
    run()
