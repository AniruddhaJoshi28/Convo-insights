"""Base repository with shared session handling."""

from sqlalchemy.ext.asyncio import AsyncSession


class BaseRepository:
    """Base class for all repositories. Receives a session per unit-of-work."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
