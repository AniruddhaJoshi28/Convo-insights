"""Repository for metadata field and document metadata operations."""

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import delete as sa_delete, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from inforag.db.models import DocumentMetadataRow, DocumentRow, MetadataFieldRow
from inforag.db.repositories.base import BaseRepository


class MetadataRepository(BaseRepository):
    """Persistence layer for custom metadata fields and document metadata values."""

    # ── Field CRUD ──────────────────────────────────────────────

    async def create_field(
        self,
        id: str,
        kb_id: str,
        name: str,
        field_type: str,
    ) -> MetadataFieldRow:
        now = datetime.now(timezone.utc)
        row = MetadataFieldRow(
            id=id,
            kb_id=kb_id,
            name=name,
            field_type=field_type,
            created_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_field(self, field_id: str) -> MetadataFieldRow | None:
        return await self.session.get(MetadataFieldRow, field_id)

    async def get_fields_by_ids(
        self, field_ids: list[str]
    ) -> dict[str, MetadataFieldRow]:
        """Fetch multiple fields in a single query. Returns {field_id: row}."""
        if not field_ids:
            return {}
        stmt = select(MetadataFieldRow).where(MetadataFieldRow.id.in_(field_ids))
        result = await self.session.execute(stmt)
        return {row.id: row for row in result.scalars().all()}

    async def get_field_by_kb_and_name(
        self, kb_id: str, name: str
    ) -> MetadataFieldRow | None:
        stmt = select(MetadataFieldRow).where(
            MetadataFieldRow.kb_id == kb_id,
            MetadataFieldRow.name == name,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_fields(self, kb_id: str) -> list[MetadataFieldRow]:
        stmt = (
            select(MetadataFieldRow)
            .where(MetadataFieldRow.kb_id == kb_id)
            .order_by(MetadataFieldRow.created_at)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def update_field(self, field_id: str, name: str) -> MetadataFieldRow | None:
        row = await self.get_field(field_id)
        if row is None:
            return None
        row.name = name
        await self.session.flush()
        return row

    async def delete_field(self, field_id: str) -> bool:
        row = await self.get_field(field_id)
        if row is None:
            return False
        await self.session.delete(row)
        await self.session.flush()
        return True

    # ── Document Metadata Values ────────────────────────────────

    async def set_document_metadata(
        self,
        doc_id: str,
        field_id: str,
        value: Any,
        field_type: str,
    ) -> DocumentMetadataRow:
        """Set a single metadata value for a document (upsert)."""
        value_text, value_number, value_date = self._resolve_value(value, field_type)

        # Check for existing row
        stmt = select(DocumentMetadataRow).where(
            DocumentMetadataRow.doc_id == doc_id,
            DocumentMetadataRow.field_id == field_id,
        )
        existing = (await self.session.execute(stmt)).scalar_one_or_none()

        if existing:
            existing.value_text = value_text
            existing.value_number = value_number
            existing.value_date = value_date
            await self.session.flush()
            return existing

        row = DocumentMetadataRow(
            doc_id=doc_id,
            field_id=field_id,
            value_text=value_text,
            value_number=value_number,
            value_date=value_date,
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_document_metadata(
        self, doc_id: str
    ) -> list[DocumentMetadataRow]:
        """Get all metadata values for a document, including field info."""
        stmt = (
            select(DocumentMetadataRow)
            .where(DocumentMetadataRow.doc_id == doc_id)
            .order_by(DocumentMetadataRow.field_id)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_document_metadata_with_fields(
        self, doc_id: str
    ) -> list[tuple[DocumentMetadataRow, MetadataFieldRow]]:
        """Get metadata values joined with field definitions in a single query."""
        stmt = (
            select(DocumentMetadataRow, MetadataFieldRow)
            .join(MetadataFieldRow, DocumentMetadataRow.field_id == MetadataFieldRow.id)
            .where(DocumentMetadataRow.doc_id == doc_id)
            .order_by(MetadataFieldRow.name)
        )
        result = await self.session.execute(stmt)
        return list(result.tuples().all())

    async def batch_set_metadata(
        self,
        doc_ids: list[str],
        field_id: str,
        value: Any,
        field_type: str,
    ) -> int:
        """Set the same metadata value across multiple documents. Returns count."""
        value_text, value_number, value_date = self._resolve_value(value, field_type)
        count = 0
        for doc_id in doc_ids:
            await self.set_document_metadata(doc_id, field_id, value, field_type)
            count += 1
        return count

    async def delete_document_metadata(self, doc_id: str, field_id: str) -> bool:
        """Delete a specific metadata value from a document."""
        stmt = select(DocumentMetadataRow).where(
            DocumentMetadataRow.doc_id == doc_id,
            DocumentMetadataRow.field_id == field_id,
        )
        row = (await self.session.execute(stmt)).scalar_one_or_none()
        if row is None:
            return False
        await self.session.delete(row)
        await self.session.flush()
        return True

    # ── Filtering ───────────────────────────────────────────────

    async def filter_doc_ids_by_metadata(
        self,
        kb_id: str,
        filters: list[dict],
    ) -> list[str]:
        """Return document IDs matching ALL metadata filter conditions.

        Each filter: {"field_id": str, "operator": str, "value": Any, "field_type": str}
        Operators: eq, ne, gt, lt, gte, lte, contains
        """
        if not filters:
            # No filters — return all doc IDs for the KB
            stmt = select(DocumentRow.id).where(DocumentRow.kb_id == kb_id)
            result = await self.session.execute(stmt)
            return [r[0] for r in result.all()]

        # Start with all doc IDs in the KB
        matching_ids: Optional[set[str]] = None

        for f in filters:
            field_id = f["field_id"]
            operator = f["operator"]
            value = f["value"]
            field_type = f.get("field_type", "string")

            value_col = self._value_column_for_type(field_type)

            stmt = select(DocumentMetadataRow.doc_id).where(
                DocumentMetadataRow.field_id == field_id
            )

            # Also join to documents to scope by kb_id
            stmt = stmt.join(
                DocumentRow, DocumentMetadataRow.doc_id == DocumentRow.id
            ).where(DocumentRow.kb_id == kb_id)

            stmt = self._apply_operator(stmt, value_col, operator, value, field_type)

            result = await self.session.execute(stmt)
            ids = {r[0] for r in result.all()}

            if matching_ids is None:
                matching_ids = ids
            else:
                matching_ids &= ids  # AND across filters

        return list(matching_ids) if matching_ids else []

    # ── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _resolve_value(
        value: Any, field_type: str
    ) -> tuple[Optional[str], Optional[float], Optional[datetime]]:
        """Convert a value to the appropriate typed columns."""
        value_text = None
        value_number = None
        value_date = None

        if field_type == "string":
            if isinstance(value, list):
                import json
                value_text = json.dumps(value)
            else:
                value_text = str(value) if value is not None else None
        elif field_type == "number":
            value_number = float(value) if value is not None else None
            value_text = str(value) if value is not None else None
        elif field_type == "date":
            if isinstance(value, datetime):
                value_date = value
            elif isinstance(value, str) and value:
                value_date = datetime.fromisoformat(value)
            value_text = str(value) if value is not None else None
        else:
            if isinstance(value, list):
                import json
                value_text = json.dumps(value)
            else:
                value_text = str(value) if value is not None else None

        return value_text, value_number, value_date

    @staticmethod
    def _value_column_for_type(field_type: str):
        """Return the appropriate DocumentMetadataRow column for a field type."""
        if field_type == "number":
            return DocumentMetadataRow.value_number
        elif field_type == "date":
            return DocumentMetadataRow.value_date
        return DocumentMetadataRow.value_text

    @staticmethod
    def _apply_operator(stmt, column, operator: str, value: Any, field_type: str):
        """Apply a comparison operator to a query."""
        if field_type == "number" and value is not None:
            value = float(value)
        elif field_type == "date" and isinstance(value, str):
            value = datetime.fromisoformat(value)

        if operator == "eq":
            stmt = stmt.where(column == value)
        elif operator == "ne":
            stmt = stmt.where(column != value)
        elif operator == "gt":
            stmt = stmt.where(column > value)
        elif operator == "lt":
            stmt = stmt.where(column < value)
        elif operator == "gte":
            stmt = stmt.where(column >= value)
        elif operator == "lte":
            stmt = stmt.where(column <= value)
        elif operator == "contains" and field_type == "string":
            stmt = stmt.where(DocumentMetadataRow.value_text.ilike(f"%{value}%"))
        return stmt
