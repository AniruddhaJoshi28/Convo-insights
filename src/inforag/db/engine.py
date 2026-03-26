"""Async database engine and session management.

Supports SQLite (default, zero-config) and PostgreSQL (production).
Configure via DATABASE_URL environment variable.
"""

import logging
from typing import Optional

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

logger = logging.getLogger("inforag.db")


class Database:
    """Singleton database manager — owns the engine and session factory."""

    def __init__(self) -> None:
        self.engine: Optional[AsyncEngine] = None
        self.session_factory: Optional[async_sessionmaker[AsyncSession]] = None

    async def connect(self, database_url: str) -> None:
        """Create the async engine and session factory."""
        # SQLite needs check_same_thread=False for async usage
        connect_args = {}
        if database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False

        self.engine = create_async_engine(
            database_url,
            echo=False,
            connect_args=connect_args,
        )
        self.session_factory = async_sessionmaker(
            self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        logger.info("Database connected: %s", database_url.split("@")[-1] if "@" in database_url else database_url)

    async def disconnect(self) -> None:
        """Dispose of the engine and release connections."""
        if self.engine is not None:
            await self.engine.dispose()
            self.engine = None
            self.session_factory = None
            logger.info("Database disconnected.")

    async def create_tables(self) -> None:
        """Create all tables from ORM metadata. Use for dev/testing only."""
        from inforag.db.models import Base

        if self.engine is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables created.")

    def get_session(self) -> AsyncSession:
        """Create a new session. Caller is responsible for closing it."""
        if self.session_factory is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self.session_factory()
