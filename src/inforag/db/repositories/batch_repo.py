"""Repository for batch upload CRUD operations."""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func, select

from inforag.db.models import BatchFailureRow, BatchRow
from inforag.db.repositories.base import BaseRepository


class BatchRepository(BaseRepository):
    """Persistence layer for batch upload metadata."""

    async def create(self, id: str, kb_id: str) -> BatchRow:
        now = datetime.now(timezone.utc)
        row = BatchRow(
            id=id,
            kb_id=kb_id,
            status="uploaded",
            created_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_by_id(self, batch_id: str) -> BatchRow | None:
        return await self.session.get(BatchRow, batch_id)

    async def get_by_kb_and_id(self, kb_id: str, batch_id: str) -> BatchRow | None:
        stmt = select(BatchRow).where(
            BatchRow.id == batch_id,
            BatchRow.kb_id == kb_id,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_kb(
        self,
        kb_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[BatchRow], int]:
        """Return paginated batches for a KB, plus total count."""
        count_stmt = select(func.count(BatchRow.id)).where(BatchRow.kb_id == kb_id)
        total = (await self.session.execute(count_stmt)).scalar_one()

        stmt = (
            select(BatchRow)
            .where(BatchRow.kb_id == kb_id)
            .order_by(BatchRow.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        return list(rows), total

    async def update_status(self, batch_id: str, status: str) -> BatchRow | None:
        row = await self.get_by_id(batch_id)
        if row is None:
            return None
        row.status = status
        row.updated_at = datetime.now(timezone.utc)
        await self.session.flush()
        return row

    async def add_failure(
        self, batch_id: str, filename: str, error: str
    ) -> BatchFailureRow:
        row = BatchFailureRow(batch_id=batch_id, filename=filename, error=error)
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_failures(self, batch_id: str) -> list[BatchFailureRow]:
        stmt = select(BatchFailureRow).where(BatchFailureRow.batch_id == batch_id)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
