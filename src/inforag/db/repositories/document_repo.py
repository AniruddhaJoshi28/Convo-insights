"""Repository for document CRUD operations."""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import case, func, select
from sqlalchemy import update as sa_update

from inforag.db.models import DocumentRow
from inforag.db.repositories.base import BaseRepository


class DocumentRepository(BaseRepository):
    """Persistence layer for document metadata."""

    async def create(
        self,
        id: str,
        kb_id: str,
        filename: str,
        storage_type: str,
        file_path: str | None = None,
        content_type: str | None = None,
        size_bytes: int = 0,
        status: str = "uploaded",
        parser: str = "text",
        batch_id: str | None = None,
        word_count: int | None = None,
        chunking_mode: str = "general",
        enabled: bool = True,
    ) -> DocumentRow:
        now = datetime.now(timezone.utc)
        row = DocumentRow(
            id=id,
            kb_id=kb_id,
            batch_id=batch_id,
            filename=filename,
            storage_type= storage_type,
            file_path=file_path,
            content_type=content_type,
            size_bytes=size_bytes,
            status=status,
            parser=parser,
            word_count=word_count,
            chunking_mode=chunking_mode,
            enabled=enabled,
            created_at=now,
            updated_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_by_id(self, doc_id: str) -> DocumentRow | None:
        return await self.session.get(DocumentRow, doc_id)

    async def get_by_kb_and_id(self, kb_id: str, doc_id: str) -> DocumentRow | None:
        stmt = select(DocumentRow).where(
            DocumentRow.id == doc_id,
            DocumentRow.kb_id == kb_id,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_kb(
        self,
        kb_id: str,
        status: Optional[str] = None,
        enabled: Optional[bool] = None,
        search: Optional[str] = None,
        sort_by: str = "created_at",
        sort_order: str = "desc",
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[DocumentRow], int]:
        """Return paginated documents for a KB with filtering, search, and sorting."""
        base = select(DocumentRow).where(DocumentRow.kb_id == kb_id)
        count_base = select(func.count(DocumentRow.id)).where(DocumentRow.kb_id == kb_id)

        if status:
            base = base.where(DocumentRow.status == status)
            count_base = count_base.where(DocumentRow.status == status)

        if enabled is not None:
            base = base.where(DocumentRow.enabled == enabled)
            count_base = count_base.where(DocumentRow.enabled == enabled)

        if search:
            pattern = f"%{search}%"
            base = base.where(DocumentRow.filename.ilike(pattern))
            count_base = count_base.where(DocumentRow.filename.ilike(pattern))

        total = (await self.session.execute(count_base)).scalar_one()

        sort_column = self._resolve_sort_column(sort_by)
        if sort_order.lower() == "desc":
            sort_column = sort_column.desc()
        else:
            sort_column = sort_column.asc()

        stmt = base.order_by(sort_column).offset((page - 1) * page_size).limit(page_size)
        rows = (await self.session.execute(stmt)).scalars().all()
        return list(rows), total

    @staticmethod
    def _resolve_sort_column(sort_by: str):
        """Map sort_by string to a DocumentRow column."""
        column_map = {
            "created_at": DocumentRow.created_at,
            "updated_at": DocumentRow.updated_at,
            "filename": DocumentRow.filename,
            "word_count": DocumentRow.word_count,
            "size_bytes": DocumentRow.size_bytes,
            "retrieval_count": DocumentRow.retrieval_count,
            "status": DocumentRow.status,
            "chunking_mode": DocumentRow.chunking_mode,
        }
        return column_map.get(sort_by, DocumentRow.created_at)

    async def count_by_kb(self, kb_id: str) -> int:
        stmt = select(func.count(DocumentRow.id)).where(DocumentRow.kb_id == kb_id)
        return (await self.session.execute(stmt)).scalar_one()

    async def get_existing_ids_in_kb(self, kb_id: str, doc_ids: list[str]) -> set[str]:
        """Return the subset of doc_ids that actually exist in the given KB."""
        if not doc_ids:
            return set()
        stmt = select(DocumentRow.id).where(
            DocumentRow.kb_id == kb_id,
            DocumentRow.id.in_(doc_ids),
        )
        result = await self.session.execute(stmt)
        return {r[0] for r in result.all()}

    async def list_by_batch(self, batch_id: str) -> list[DocumentRow]:
        stmt = select(DocumentRow).where(DocumentRow.batch_id == batch_id).order_by(
            DocumentRow.created_at
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def update_status(self, doc_id: str, status: str, **fields) -> DocumentRow | None:
        row = await self.get_by_id(doc_id)
        if row is None:
            return None
        row.status = status
        for key, value in fields.items():
            if hasattr(row, key):
                setattr(row, key, value)
        row.updated_at = datetime.now(timezone.utc)
        await self.session.flush()
        return row

    async def update(self, doc_id: str, **fields) -> DocumentRow | None:
        """Update arbitrary fields on a document. Returns None if not found."""
        row = await self.get_by_id(doc_id)
        if row is None:
            return None
        for key, value in fields.items():
            if hasattr(row, key):
                setattr(row, key, value)
        row.updated_at = datetime.now(timezone.utc)
        await self.session.flush()
        return row

    async def increment_retrieval_count(self, doc_ids: list[str]) -> None:
        """Atomically increment retrieval_count for a list of document IDs."""
        if not doc_ids:
            return
        stmt = (
            sa_update(DocumentRow)
            .where(DocumentRow.id.in_(doc_ids))
            .values(retrieval_count=DocumentRow.retrieval_count + 1)
        )
        await self.session.execute(stmt)
        await self.session.flush()

    async def bulk_update_enabled(self, kb_id: str, doc_ids: list[str], enabled: bool) -> int:
        """Enable or disable multiple documents. Returns count updated."""
        stmt = (
            sa_update(DocumentRow)
            .where(DocumentRow.id.in_(doc_ids), DocumentRow.kb_id == kb_id)
            .values(enabled=enabled, updated_at=datetime.now(timezone.utc))
        )
        result = await self.session.execute(stmt)
        await self.session.flush()
        return result.rowcount

    async def bulk_delete(self, kb_id: str, doc_ids: list[str]) -> int:
        """Delete multiple documents by IDs within a KB. Returns count deleted."""
        stmt = select(DocumentRow).where(
            DocumentRow.id.in_(doc_ids), DocumentRow.kb_id == kb_id
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        count = len(rows)
        for row in rows:
            await self.session.delete(row)
        await self.session.flush()
        return count

    async def get_kb_stats(self, kb_id: str) -> dict:
        """Get aggregate stats for a KB's documents."""
        stmt = select(
            func.count(DocumentRow.id).label("total_documents"),
            func.coalesce(func.sum(DocumentRow.word_count), 0).label("total_words"),
            func.count(case((DocumentRow.status == "uploaded", 1))).label("uploaded_count"),
            func.count(case((DocumentRow.status == "processing", 1))).label("processing_count"),
            func.count(case((DocumentRow.status == "ready", 1))).label("ready_count"),
            func.count(case((DocumentRow.status == "failed", 1))).label("failed_count"),
            func.count(case((DocumentRow.enabled == True, 1))).label("enabled_count"),  # noqa: E712
            func.count(case((DocumentRow.enabled == False, 1))).label("disabled_count"),  # noqa: E712
        ).where(DocumentRow.kb_id == kb_id)

        result = (await self.session.execute(stmt)).one()
        return {
            "total_documents": result.total_documents,
            "total_words": result.total_words,
            "status_counts": {
                "uploaded": result.uploaded_count,
                "processing": result.processing_count,
                "ready": result.ready_count,
                "failed": result.failed_count,
            },
            "enabled_count": result.enabled_count,
            "disabled_count": result.disabled_count,
        }

    async def delete(self, doc_id: str) -> bool:
        row = await self.get_by_id(doc_id)
        if row is None:
            return False
        await self.session.delete(row)
        await self.session.flush()
        return True

    async def claim_for_processing(self, doc_id: str, expected_status: str = "uploaded") -> int:
        """Atomically claim a document for processing (distributed lock).

        Sets status to 'processing' only if the current status matches
        *expected_status*.  Returns the number of rows updated (0 or 1).
        A return value of 0 means another pod already claimed this document.
        """
        stmt = (
            sa_update(DocumentRow)
            .where(DocumentRow.id == doc_id, DocumentRow.status.in_(["uploaded", "failed", "fetched"]))
            .values(status="processing", updated_at=datetime.now(timezone.utc))
        )
        result = await self.session.execute(stmt)
        await self.session.flush()
        return result.rowcount

    async def delete_by_kb(self, kb_id: str) -> int:
        """Delete all documents for a KB. Returns count deleted."""
        stmt = select(DocumentRow).where(DocumentRow.kb_id == kb_id)
        rows = (await self.session.execute(stmt)).scalars().all()
        count = len(rows)
        for row in rows:
            await self.session.delete(row)
        await self.session.flush()
        return count
