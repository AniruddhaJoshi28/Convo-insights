"""Metadata field and document metadata operations for knowledgebases."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from inforag.db.repositories import DocumentRepository, MetadataRepository
from inforag.exceptions import DocumentNotFoundError

if TYPE_CHECKING:
    from inforag.services.kb_manager import KBInstance, KnowledgebaseManager

logger = logging.getLogger(__name__)


class MetadataManager:
    """Manages metadata fields and document metadata for knowledgebases."""

    def __init__(self, mgr: KnowledgebaseManager) -> None:
        self._mgr = mgr

    async def create_metadata_field(
        self, kb: KBInstance, name: str, field_type: str
    ) -> dict[str, Any]:
        """Create a custom metadata field for this KB."""
        if self._mgr._db is None:
            raise RuntimeError("Database not available.")

        async with self._mgr._get_session() as session:
            repo = MetadataRepository(session)
            # Check for duplicate name
            existing = await repo.get_field_by_kb_and_name(kb.kb_id, name)
            if existing is not None:
                from inforag.exceptions import MetadataFieldAlreadyExistsError
                raise MetadataFieldAlreadyExistsError(name)

            field_id = self._mgr._generate_field_id(name)
            row = await repo.create_field(
                id=field_id, kb_id=kb.kb_id, name=name, field_type=field_type
            )
            await session.commit()
            return {
                "id": row.id,
                "name": row.name,
                "field_type": row.field_type,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }

    async def list_metadata_fields(self, kb: KBInstance) -> list[dict[str, Any]]:
        """List all metadata fields defined for a KB."""
        if self._mgr._db is None:
            return []

        async with self._mgr._get_session() as session:
            repo = MetadataRepository(session)
            rows = await repo.list_fields(kb.kb_id)
            return [
                {
                    "id": row.id,
                    "name": row.name,
                    "field_type": row.field_type,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]

    async def update_metadata_field(
        self, kb: KBInstance, field_id: str, name: str
    ) -> dict[str, Any]:
        """Rename a metadata field."""
        if self._mgr._db is None:
            raise RuntimeError("Database not available.")

        async with self._mgr._get_session() as session:
            repo = MetadataRepository(session)
            row = await repo.get_field(field_id)
            if row is None or row.kb_id != kb.kb_id:
                from inforag.exceptions import MetadataFieldNotFoundError
                raise MetadataFieldNotFoundError(field_id)

            # Check duplicate name
            existing = await repo.get_field_by_kb_and_name(kb.kb_id, name)
            if existing is not None and existing.id != field_id:
                from inforag.exceptions import MetadataFieldAlreadyExistsError
                raise MetadataFieldAlreadyExistsError(name)

            updated = await repo.update_field(field_id, name)
            await session.commit()
            return {
                "id": updated.id,
                "name": updated.name,
                "field_type": updated.field_type,
                "created_at": updated.created_at.isoformat() if updated.created_at else None,
            }

    async def delete_metadata_field(self, kb: KBInstance, field_id: str) -> None:
        """Delete a metadata field and all its values."""
        if self._mgr._db is None:
            raise RuntimeError("Database not available.")

        async with self._mgr._get_session() as session:
            repo = MetadataRepository(session)
            row = await repo.get_field(field_id)
            if row is None or row.kb_id != kb.kb_id:
                from inforag.exceptions import MetadataFieldNotFoundError
                raise MetadataFieldNotFoundError(field_id)

            await repo.delete_field(field_id)
            await session.commit()

    async def set_document_metadata(
        self, kb: KBInstance, doc_id: str, metadata_list: list[dict]
    ) -> dict[str, Any]:
        """Set metadata values on a document."""
        if self._mgr._db is None:
            raise RuntimeError("Database not available.")

        async with self._mgr._get_session() as session:
            doc_repo = DocumentRepository(session)
            doc = await doc_repo.get_by_kb_and_id(kb.kb_id, doc_id)
            if doc is None:
                raise DocumentNotFoundError(doc_id)

            meta_repo = MetadataRepository(session)
            set_count = 0
            for item in metadata_list:
                field = await meta_repo.get_field(item["field_id"])
                if field is None or field.kb_id != kb.kb_id:
                    continue
                await meta_repo.set_document_metadata(
                    doc_id=doc_id,
                    field_id=item["field_id"],
                    value=item["value"],
                    field_type=field.field_type,
                )
                set_count += 1
            await session.commit()

        # Sync to Qdrant so chunk payloads reflect the updated metadata
        if set_count > 0:
            # Ensure RAG/LightRAG is initialized (applies monkey-patch and Qdrant client)
            try:
                await self._mgr._ensure_rag_initialized(kb)
            except Exception as e:
                logger.warning("KB %s: Could not init RAG for metadata sync: %s", kb.kb_id, e)
            meta_res = await self.get_document_metadata(kb, doc_id)
            metadata_dict = {m["field_name"]: m["value"] for m in meta_res.get("metadata", [])}
            if metadata_dict:
                await self._sync_metadata_to_qdrant(kb, doc_id, metadata_dict)

        return {"doc_id": doc_id, "fields_set": set_count}

    async def get_document_metadata(
        self, kb: KBInstance, doc_id: str
    ) -> dict[str, Any]:
        """Get all metadata values for a document."""
        if self._mgr._db is None:
            return {"doc_id": doc_id, "metadata": []}

        async with self._mgr._get_session() as session:
            doc_repo = DocumentRepository(session)
            doc = await doc_repo.get_by_kb_and_id(kb.kb_id, doc_id)
            if doc is None:
                raise DocumentNotFoundError(doc_id)

            meta_repo = MetadataRepository(session)
            # Single joined query instead of N+1
            rows_with_fields = await meta_repo.get_document_metadata_with_fields(doc_id)

            metadata = []
            for row, field in rows_with_fields:
                if field.field_type == "number":
                    value = row.value_number
                elif field.field_type == "date":
                    value = row.value_date.isoformat() if row.value_date else None
                else:
                    value = row.value_text
                    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
                        import json
                        try:
                            value = json.loads(value)
                        except:
                            pass
                metadata.append({
                    "field_id": field.id,
                    "field_name": field.name,
                    "field_type": field.field_type,
                    "value": value,
                })

        return {"doc_id": doc_id, "metadata": metadata}

    async def _sync_metadata_to_qdrant(
        self, kb: "KBInstance", doc_id: str, metadata_dict: dict
    ) -> None:
        """Push metadata into matching Qdrant chunk payloads for a document.
        
        Scrolls the chunks collection for all points where full_doc_id == doc_id
        and overwrites the 'metadata' field in each payload.
        """
        try:
            rag = kb.rag
            if rag is None or rag.lightrag is None:
                logger.warning(
                    "KB %s: RAG not initialized, skipping Qdrant metadata sync for %s",
                    kb.kb_id, doc_id,
                )
                return

            chunks_vdb = rag.lightrag.chunks_vdb
            if not hasattr(chunks_vdb, "_client") or chunks_vdb._client is None:
                logger.warning(
                    "KB %s: Qdrant client not available, skipping metadata sync for %s",
                    kb.kb_id, doc_id,
                )
                return

            from qdrant_client import models as qdrant_models

            collection_name = chunks_vdb.final_namespace
            workspace = chunks_vdb.effective_workspace

            # Scroll through all chunk points for this document
            offset = None
            point_ids_to_update = []
            while True:
                result = chunks_vdb._client.scroll(
                    collection_name=collection_name,
                    scroll_filter=qdrant_models.Filter(
                        must=[
                            qdrant_models.FieldCondition(
                                key="workspace_id",
                                match=qdrant_models.MatchValue(value=workspace),
                            ),
                            qdrant_models.FieldCondition(
                                key="full_doc_id",
                                match=qdrant_models.MatchValue(value=doc_id),
                            ),
                        ]
                    ),
                    limit=100,
                    offset=offset,
                    with_payload=False,
                )
                points, next_offset = result
                point_ids_to_update.extend([p.id for p in points])
                if next_offset is None:
                    break
                offset = next_offset

            if not point_ids_to_update:
                logger.info(
                    "KB %s: No Qdrant chunks found for doc_id=%s (may not be indexed yet)",
                    kb.kb_id, doc_id,
                )
                return

            # Format metadata as flat dict: {"field_name": value, ...}
            # consistent with RAGAnything's updated flat-dict behavior.
            final_metadata = metadata_dict

            # Set the metadata payload on all matching points
            chunks_vdb._client.set_payload(
                collection_name=collection_name,
                payload={"metadata": final_metadata},
                points=point_ids_to_update,
            )
            logger.info(
                "KB %s: Updated metadata on %d Qdrant chunks for doc_id=%s",
                kb.kb_id, len(point_ids_to_update), doc_id,
            )
        except Exception as e:
            logger.warning(
                "KB %s: Failed to sync metadata to Qdrant for doc_id=%s: %s",
                kb.kb_id, doc_id, e,
            )


    async def batch_set_metadata(
        self, kb: KBInstance, doc_ids: list[str], metadata_list: list[dict]
    ) -> dict[str, Any]:
        """Set metadata across multiple documents."""
        if self._mgr._db is None:
            return {"affected_documents": 0, "fields_set": 0}

        async with self._mgr._get_session() as session:
            meta_repo = MetadataRepository(session)
            doc_repo = DocumentRepository(session)

            # Prefetch all referenced fields in one query
            field_ids = [item["field_id"] for item in metadata_list]
            fields_map = await meta_repo.get_fields_by_ids(field_ids)

            # Validate all doc_ids exist in this KB in one query
            valid_doc_ids = await doc_repo.get_existing_ids_in_kb(kb.kb_id, doc_ids)

            affected_docs = set()
            fields_set = 0

            for item in metadata_list:
                field = fields_map.get(item["field_id"])
                if field is None or field.kb_id != kb.kb_id:
                    continue
                for doc_id in doc_ids:
                    if doc_id not in valid_doc_ids:
                        continue
                    await meta_repo.set_document_metadata(
                        doc_id=doc_id,
                        field_id=item["field_id"],
                        value=item["value"],
                        field_type=field.field_type,
                    )
                    affected_docs.add(doc_id)
                    fields_set += 1
            await session.commit()

        return {"affected_documents": len(affected_docs), "fields_set": fields_set}

    async def filter_documents_by_metadata(
        self, kb: KBInstance, filters: list[dict]
    ) -> list[str]:
        """Filter document IDs by metadata conditions."""
        if self._mgr._db is None:
            return []

        async with self._mgr._get_session() as session:
            meta_repo = MetadataRepository(session)
            # Prefetch all referenced fields in one query
            field_ids = [f["field_id"] for f in filters]
            fields_map = await meta_repo.get_fields_by_ids(field_ids)

            resolved = []
            for f in filters:
                field = fields_map.get(f["field_id"])
                if field is None:
                    continue
                resolved.append({
                    "field_id": f["field_id"],
                    "operator": f.get("operator", "eq"),
                    "value": f["value"],
                    "field_type": field.field_type,
                })
            return await meta_repo.filter_doc_ids_by_metadata(kb.kb_id, resolved)
