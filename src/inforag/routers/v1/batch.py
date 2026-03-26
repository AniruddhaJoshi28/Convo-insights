"""Batch upload and processing endpoints for knowledgebases."""

from typing import Optional

from fastapi import APIRouter, Depends, File, Query, UploadFile

from inforag.config import settings
from inforag.dependencies import get_kb_manager, verify_api_key
from inforag.exceptions import BatchTooLargeError
from inforag.upload_security import sanitize_filename, validate_upload_size
from inforag.models.batch import (
    BatchDocumentInfo,
    BatchListItem,
    BatchProcessResponse,
    BatchProgressResponse,
    BatchStatus,
    BatchUploadFailure,
    BatchUploadResponse,
)
from inforag.models.responses import error_responses
from inforag.services.kb_manager import KnowledgebaseManager

router = APIRouter()


@router.post(
    "/{kb_id}/batches",
    summary="Batch upload documents",
    response_model=BatchUploadResponse,
    status_code=201,
    responses=error_responses(400, 401, 404, 422, 500),
)
async def batch_upload(
    kb_id: str,
    files: list[UploadFile] = File(..., description="One or more document files to upload.",json_schema_extra={"items": {"type": "string", "format": "binary"}}),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Upload multiple documents as a batch.

    Accepts multiple files in a single request. Returns a batch_id
    that can be used to track processing progress.
    """
    if len(files) > settings.max_batch_files:
        raise BatchTooLargeError(count=len(files), max_count=settings.max_batch_files)

    kb = mgr.get_kb(kb_id)

    # Read all files into memory with size and name validation
    file_data = []
    for f in files:
        content = await f.read()
        validate_upload_size(content)
        safe_name = sanitize_filename(f.filename)
        file_data.append((safe_name, content))

    batch = await mgr.create_batch_upload(kb, file_data)

    return BatchUploadResponse(
        batch_id=batch["batch_id"],
        kb_id=kb_id,
        total_documents=len(batch["documents"]),
        uploaded=[BatchDocumentInfo(**d) for d in batch["documents"]],
        failed=[BatchUploadFailure(**f) for f in batch["failed_uploads"]],
        status=BatchStatus.UPLOADED,
        created_at=batch["created_at"],
    )


@router.get(
    "/{kb_id}/batches",
    summary="List batches",
    responses=error_responses(401, 404, 500),
)
async def list_batches(
    kb_id: str,
    page: int = Query(1, ge=1, description="Page number (1-indexed)."),
    page_size: int = Query(20, ge=1, le=100, description="Items per page (1-100)."),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """List all batches for a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    all_batches = await mgr.list_batches(kb)

    total = len(all_batches)
    start = (page - 1) * page_size
    end = start + page_size
    paginated = all_batches[start:end]

    items = []
    for b in paginated:
        docs = b.get("documents", [])
        total_docs = len(docs)
        completed = sum(1 for d in docs if d.get("status") in ("completed", "ready", "processed"))
        failed = sum(1 for d in docs if d.get("status") == "failed")
        progress = (completed / total_docs * 100) if total_docs > 0 else 0.0

        # Determine status
        if completed == total_docs:
            status = BatchStatus.COMPLETED
        elif any(d.get("status") == "processing" for d in docs):
            status = BatchStatus.PROCESSING
        elif failed > 0 and completed > 0:
            status = BatchStatus.PARTIAL_FAILURE
        elif failed == total_docs:
            status = BatchStatus.FAILED
        else:
            status = BatchStatus.UPLOADED

        items.append(BatchListItem(
            batch_id=b["batch_id"],
            status=status,
            total=total_docs,
            completed=completed,
            failed=failed,
            progress_percent=round(progress, 1),
            created_at=b["created_at"],
        ))

    return {
        "batches": [item.model_dump() for item in items],
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total_count": total,
            "total_pages": (total + page_size - 1) // page_size if total > 0 else 0,
            "has_next": end < total,
            "has_prev": page > 1,
        },
    }


@router.get(
    "/{kb_id}/batches/{batch_id}",
    summary="Get batch status",
    response_model=BatchProgressResponse,
    responses=error_responses(401, 404, 500),
)
async def get_batch_status(
    kb_id: str,
    batch_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Get batch processing status with per-document progress.

    Returns aggregate counts (uploaded, processing, completed, failed)
    and a progress percentage. Also includes per-document status.
    """
    kb = mgr.get_kb(kb_id)
    status = await mgr.get_batch_status(kb, batch_id)

    return BatchProgressResponse(
        batch_id=status["batch_id"],
        kb_id=status["kb_id"],
        status=BatchStatus(status["status"]),
        total=status["total"],
        uploaded=status["uploaded"],
        processing=status["processing"],
        completed=status["completed"],
        failed=status["failed"],
        progress_percent=status["progress_percent"],
        documents=[BatchDocumentInfo(**d) for d in status["documents"]],
        created_at=status["created_at"],
        updated_at=status.get("updated_at"),
    )


@router.post(
    "/{kb_id}/batches/{batch_id}/process",
    summary="Process batch",
    response_model=BatchProcessResponse,
    status_code=202,
    responses=error_responses(401, 404, 500),
)
async def process_batch(
    kb_id: str,
    batch_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Start processing all documents in a batch.

    Kicks off background processing for every document in the batch.
    Use GET /{kb_id}/batches/{batch_id} to poll for progress.
    """
    kb = mgr.get_kb(kb_id)
    batch = await mgr.process_batch(kb, batch_id)

    return BatchProcessResponse(
        batch_id=batch_id,
        status=BatchStatus.PROCESSING,
        message=f"Started processing {len(batch['documents'])} documents",
        total_documents=len(batch["documents"]),
    )
