"""Batch upload and processing operations for knowledgebases."""

from __future__ import annotations

import collections
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from inforag.db.repositories import BatchRepository, DocumentRepository
from inforag.exceptions import BatchNotFoundError, DocumentNotFoundError

if TYPE_CHECKING:
    from inforag.services.kb_manager import KBInstance, KnowledgebaseManager

logger = logging.getLogger(__name__)


class BatchManager:
    """Manages batch upload and processing operations for knowledgebases."""

    def __init__(self, mgr: KnowledgebaseManager) -> None:
        self._mgr = mgr
        # In-memory fallback for when no DB is available (tests, legacy mode).
        # Bounded to prevent unbounded growth in long-running processes.
        self._mem_batches: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._max_mem_batches: int = 1000

    async def create_batch_upload(
        self, kb: KBInstance, files: list[tuple[str, bytes]]
    ) -> dict[str, Any]:
        """Upload multiple files as a batch."""
        batch_id = self._mgr._generate_batch_id()
        now = datetime.now(timezone.utc)

        # Persist batch to DB
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                batch_repo = BatchRepository(session)
                await batch_repo.create(id=batch_id, kb_id=kb.kb_id)
                await session.commit()

        uploaded = []
        failed = []

        for filename, content in files:
            try:
                doc_info = await self._mgr.save_upload(kb, filename, content, batch_id=batch_id)
                uploaded.append({
                    "doc_id": doc_info["id"],
                    "filename": doc_info["filename"],
                    "status": "uploaded",
                    "size_bytes": doc_info["size_bytes"],
                })
            except Exception as e:
                failed.append({"filename": filename, "error": str(e)})
                # Record failure in DB
                if self._mgr._db is not None:
                    async with self._mgr._get_session() as session:
                        batch_repo = BatchRepository(session)
                        await batch_repo.add_failure(batch_id, filename, str(e))
                        await session.commit()

        batch = {
            "batch_id": batch_id,
            "kb_id": kb.kb_id,
            "documents": uploaded,
            "failed_uploads": failed,
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }

        # In-memory fallback (bounded — evict oldest when full)
        if self._mgr._db is None:
            self._mem_batches[batch_id] = batch
            while len(self._mem_batches) > self._max_mem_batches:
                self._mem_batches.popitem(last=False)

        logger.info(
            "KB %s: batch %s created with %d docs (%d failed)",
            kb.kb_id, batch_id, len(uploaded), len(failed),
        )
        return batch

    def get_batch(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        """Get batch metadata (sync, in-memory only). Raises BatchNotFoundError."""
        batch = self._mem_batches.get(batch_id)
        if batch is not None and batch["kb_id"] == kb.kb_id:
            return batch
        raise BatchNotFoundError(batch_id)

    async def get_batch_async(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        """Get batch metadata from DB, falling back to in-memory."""
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                batch_repo = BatchRepository(session)
                row = await batch_repo.get_by_kb_and_id(kb.kb_id, batch_id)
                if row is not None:
                    doc_repo = DocumentRepository(session)
                    docs = await doc_repo.list_by_batch(batch_id)
                    failures = await batch_repo.get_failures(batch_id)
                    return {
                        "batch_id": row.id,
                        "kb_id": row.kb_id,
                        "documents": [
                            {
                                "doc_id": d.id,
                                "filename": d.filename,
                                "status": d.status,
                                "size_bytes": d.size_bytes,
                                "error_message": d.error_message,
                            }
                            for d in docs
                        ],
                        "failed_uploads": [
                            {"filename": f.filename, "error": f.error}
                            for f in failures
                        ],
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                    }

        # In-memory fallback
        batch = self._mem_batches.get(batch_id)
        if batch is not None and batch["kb_id"] == kb.kb_id:
            return batch

        raise BatchNotFoundError(batch_id)

    async def list_batches(self, kb: KBInstance) -> list[dict[str, Any]]:
        """List all batches for a KB."""
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                batch_repo = BatchRepository(session)
                doc_repo = DocumentRepository(session)
                rows, _ = await batch_repo.list_by_kb(kb.kb_id, page=1, page_size=10000)
                batches = []
                for row in rows:
                    docs = await doc_repo.list_by_batch(row.id)
                    batches.append({
                        "batch_id": row.id,
                        "kb_id": row.kb_id,
                        "status": row.status,
                        "documents": [
                            {
                                "doc_id": d.id,
                                "filename": d.filename,
                                "status": d.status,
                                "size_bytes": d.size_bytes,
                                "error_message": d.error_message,
                            }
                            for d in docs
                        ],
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                    })
                return batches

        # In-memory fallback
        return [b for b in self._mem_batches.values() if b["kb_id"] == kb.kb_id]

    async def process_batch(self, kb: KBInstance, batch_id: str, parse_method: str = "auto") -> dict[str, Any]:
        """Start processing all documents in a batch."""
        batch = await self.get_batch_async(kb, batch_id)

        started = 0
        for doc in batch["documents"]:
            doc_id = doc["doc_id"]
            doc_dir = kb.upload_dir / doc_id
            if not doc_dir.exists():
                doc["status"] = "failed"
                doc["error_message"] = "Upload directory not found"
                if self._mgr._db is not None:
                    async with self._mgr._get_session() as session:
                        repo = DocumentRepository(session)
                        await repo.update_status(doc_id, "failed", error_message="Upload directory not found")
                        await session.commit()
                continue

            files = list(doc_dir.iterdir())
            if not files:
                doc["status"] = "failed"
                doc["error_message"] = "No file found in upload directory"
                if self._mgr._db is not None:
                    async with self._mgr._get_session() as session:
                        repo = DocumentRepository(session)
                        await repo.update_status(doc_id, "failed", error_message="No file found in upload directory")
                        await session.commit()
                continue

            try:
                self._mgr.start_processing(kb, doc_id, str(files[0]), parse_method=parse_method)
                doc["status"] = "processing"
                started += 1
            except Exception as e:
                doc["status"] = "failed"
                doc["error_message"] = str(e)

        # Update batch status
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                batch_repo = BatchRepository(session)
                await batch_repo.update_status(batch_id, "processing")
                await session.commit()

        batch["updated_at"] = datetime.now(timezone.utc).isoformat()

        logger.info(
            "KB %s: batch %s started processing %d/%d docs",
            kb.kb_id, batch_id, started, len(batch["documents"]),
        )
        return batch

    async def get_batch_status(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        """Get aggregated batch status with per-document progress."""
        batch = await self.get_batch_async(kb, batch_id)
        total = len(batch["documents"])
        counts = {"uploaded": 0, "processing": 0, "completed": 0, "failed": 0}

        for doc in batch["documents"]:
            doc_id = doc["doc_id"]
            try:
                status_info = await self._mgr.get_document_status(kb, doc_id)
                raw_status = status_info.get("status", "unknown")
                if raw_status in ("ready", "processed"):
                    doc["status"] = "completed"
                elif raw_status in ("handling", "processing"):
                    doc["status"] = "processing"
                elif raw_status == "failed":
                    doc["status"] = "failed"
                    doc["error_message"] = status_info.get("error_message")
                else:
                    doc["status"] = raw_status
            except DocumentNotFoundError:
                doc["status"] = "failed"
                doc["error_message"] = "Document not found"
            except Exception as e:
                doc["status"] = "failed"
                doc["error_message"] = str(e)

            bucket = doc["status"] if doc["status"] in counts else "uploaded"
            counts[bucket] = counts.get(bucket, 0) + 1

        if counts["failed"] == total:
            overall = "failed"
        elif counts["completed"] == total:
            overall = "completed"
        elif counts["completed"] > 0 and counts["processing"] == 0 and counts["uploaded"] == 0:
            overall = "partial_failure" if counts["failed"] > 0 else "completed"
        elif counts["processing"] > 0 or counts["completed"] > 0:
            overall = "processing"
        else:
            overall = "uploaded"

        progress = (counts["completed"] / total * 100) if total > 0 else 0.0

        return {
            "batch_id": batch_id,
            "kb_id": kb.kb_id,
            "status": overall,
            "total": total,
            "uploaded": counts["uploaded"],
            "processing": counts["processing"],
            "completed": counts["completed"],
            "failed": counts["failed"],
            "progress_percent": round(progress, 1),
            "documents": batch["documents"],
            "created_at": batch["created_at"],
            "updated_at": batch.get("updated_at"),
        }
