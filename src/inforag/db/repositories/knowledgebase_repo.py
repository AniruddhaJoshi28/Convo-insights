"""Repository for knowledgebase CRUD operations."""

from datetime import datetime, timezone

from sqlalchemy import func, select

from inforag.db.models import KnowledgebaseRow
from inforag.db.repositories.base import BaseRepository


class KnowledgebaseRepository(BaseRepository):
    """Persistence layer for knowledgebase metadata."""

    async def create(
        self,
        id: str,
        name: str,
        description: str = "",
        storage_type: str ="",
        graph_enabled: bool = True,
        llm_model: str | None = None,
        llm_api_base: str | None = None,
        llm_api_key: str | None = None,
        embedding_model: str | None = None,
        embedding_api_base: str | None = None,
        embedding_api_key: str | None = None,
        embedding_dimensions: int | None = None,
        embedding_max_tokens: int | None = None,
    ) -> KnowledgebaseRow:
        now = datetime.now(timezone.utc)
        row = KnowledgebaseRow(
            id=id,
            name=name,
            description=description,
            storage_type= storage_type,
            status="active",
            graph_enabled=graph_enabled,
            llm_model=llm_model,
            llm_api_base=llm_api_base,
            llm_api_key=llm_api_key,
            embedding_model=embedding_model,
            embedding_api_base=embedding_api_base,
            embedding_api_key=embedding_api_key,
            embedding_dimensions=embedding_dimensions,
            embedding_max_tokens=embedding_max_tokens,
            created_at=now,
            updated_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_by_id(self, kb_id: str) -> KnowledgebaseRow | None:
        return await self.session.get(KnowledgebaseRow, kb_id)

    async def get_by_name_ci(self, name: str) -> KnowledgebaseRow | None:
        """Case-insensitive name lookup."""
        stmt = select(KnowledgebaseRow).where(
            func.lower(KnowledgebaseRow.name) == name.lower()
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_all(self) -> list[KnowledgebaseRow]:
        stmt = select(KnowledgebaseRow).order_by(KnowledgebaseRow.created_at)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def update(self, kb_id: str, **fields) -> KnowledgebaseRow | None:
        row = await self.get_by_id(kb_id)
        if row is None:
            return None
        for key, value in fields.items():
            if hasattr(row, key):
                setattr(row, key, value)
        row.updated_at = datetime.now(timezone.utc)
        await self.session.flush()
        return row

    async def delete(self, kb_id: str) -> bool:
        row = await self.get_by_id(kb_id)
        if row is None:
            return False
        await self.session.delete(row)
        await self.session.flush()
        return True
