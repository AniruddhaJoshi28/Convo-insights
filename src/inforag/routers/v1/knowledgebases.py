"""Knowledgebase CRUD and KB-scoped document/query endpoints."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import zipfile
import tarfile
import gzip
import asyncio
import io
import os
from fastapi import HTTPException
from inforag.db.models import KnowledgebaseRow
from inforag.middleware.s3 import S3Connector
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from inforag.db.repositories.document_repo import DocumentRepository
from botocore.exceptions import ClientError
from inforag.middleware.documents import extract_archive_contents
from inforag.dependencies import get_kb_manager, verify_api_key
from inforag.exceptions import DocumentNotFoundError
from inforag.upload_security import sanitize_filename, validate_upload_size
from inforag.middleware.s3 import process_s3_fetch
from inforag.models.common import DeleteResponse
from inforag.models.documents import (
    BulkDocumentActionRequest,
    BulkDocumentActionResponse,
    DocumentProcessRequest,
    DocumentProcessResponse,
    DocumentStatus,
    DocumentUpdateRequest,
    DocumentUploadResponse,
    KBStatsResponse,
    TextInsertRequest,
    TextInsertResponse,
)
from inforag.models.metadata import (
    BatchMetadataRequest,
    BatchMetadataResponse,
    DocumentMetadataResponse,
    DocumentMetadataSetRequest,
    MetadataFieldCreateRequest,
    MetadataFieldResponse,
    MetadataFieldUpdateRequest,
)
from inforag.models.knowledgebases import (
    KnowledgebaseCreateRequest,
    KnowledgebaseResponse,
    KnowledgebaseStatus,
    KnowledgebaseUpdateRequest,
    S3ConfigRequest
)
from inforag.models.queries import (
    MultimodalQueryRequest,
    QueryRequest,
    QueryResponse,
    StreamChunk,
    VLMQueryRequest,
    VLMQueryResponse,
)
from inforag.models.responses import error_responses
from inforag.services.kb_manager import KnowledgebaseManager

router = APIRouter()


def _map_status(raw_status: str) -> str:
    """Map LightRAG/RAGAnything status to InfoRAG DocumentStatus."""
    mapping = {
        "ready": "uploaded",
        "pending": "uploaded",
        "handling": "processing",
        "processing": "processing",
        "processed": "ready",
        "failed": "failed",
        "uploaded": "uploaded",
    }
    return mapping.get(raw_status.lower(), raw_status)


async def _kb_response(mgr: KnowledgebaseManager, kb) -> dict:
    """Build a KnowledgebaseResponse dict from a KBInstance."""
    doc_count = await mgr.get_document_count(kb)
    return {
        "id": kb.kb_id,
        "name": kb.name,
        "description": kb.description,
        "status": KnowledgebaseStatus.ACTIVE,
        "graph_enabled": kb.graph_enabled,
        "document_count": doc_count,
        "llm_model": kb.llm_model,
        "llm_api_base": kb.llm_api_base,
        "embedding_model": kb.embedding_model,
        "embedding_api_base": kb.embedding_api_base,
        "embedding_dimensions": kb.embedding_dimensions,
        "embedding_max_tokens": kb.embedding_max_tokens,
        "created_at": kb.created_at,
        "updated_at": kb.updated_at,
    }


# ========================
# KB CRUD (5 endpoints)
# ========================


@router.post(
    "",
    summary="Create knowledgebase",
    response_model=KnowledgebaseResponse,
    status_code=201,
    responses=error_responses(401, 409, 422, 500),
)
async def create_knowledgebase(
    request: KnowledgebaseCreateRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Create a new knowledgebase."""
    kb = await mgr.create_kb(
        request.name, request.description,
        storage_type = request.storage_type,
        graph_enabled=request.graph_enabled,
        llm_model=request.llm_model,
        llm_api_base=request.llm_api_base,
        llm_api_key=request.llm_api_key,
        embedding_model=request.embedding_model,
        embedding_api_base=request.embedding_api_base,
        embedding_api_key=request.embedding_api_key,
        embedding_dimensions=request.embedding_dimensions,
        embedding_max_tokens=request.embedding_max_tokens,
    )
    return await _kb_response(mgr, kb)


@router.get(
    "",
    summary="List knowledgebases",
    responses=error_responses(401, 500),
)
async def list_knowledgebases(
    page: int = Query(1, ge=1, description="Page number (1-indexed)."),
    page_size: int = Query(20, ge=1, le=100, description="Items per page (1-100)."),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """List all knowledgebases with pagination."""
    all_kbs = mgr.list_kbs()
    total = len(all_kbs)
    start = (page - 1) * page_size
    end = start + page_size
    paginated = all_kbs[start:end]

    items = []
    for kb in paginated:
        items.append(await _kb_response(mgr, kb))

    return {
        "knowledgebases": items,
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
    "/{kb_id}",
    summary="Get knowledgebase",
    response_model=KnowledgebaseResponse,
    responses=error_responses(401, 404, 500),
)
async def get_knowledgebase(
    kb_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Get knowledgebase details and stats."""
    kb = mgr.get_kb(kb_id)
    return await _kb_response(mgr, kb)


@router.patch(
    "/{kb_id}",
    summary="Update knowledgebase",
    response_model=KnowledgebaseResponse,
    responses=error_responses(401, 404, 409, 422, 500),
)
async def update_knowledgebase(
    kb_id: str,
    request: KnowledgebaseUpdateRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Update knowledgebase name and/or description."""
    update_fields = request.model_dump(exclude_none=True)
    kb = await mgr.update_kb(kb_id, **update_fields)
    return await _kb_response(mgr, kb)


@router.delete(
    "/{kb_id}",
    summary="Delete knowledgebase",
    response_model=DeleteResponse,
    responses=error_responses(401, 404, 500),
)
async def delete_knowledgebase(
    kb_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Delete a knowledgebase and all its data."""
    await mgr.delete_kb(kb_id)
    return {"status": "deleted", "id": kb_id}



# ====================================
# KB Stats
# ====================================


@router.get(
    "/{kb_id}/stats",
    summary="Get KB statistics",
    response_model=KBStatsResponse,
    responses=error_responses(401, 404, 500),
)
async def get_kb_stats(
    kb_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Get aggregate statistics for a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    return await mgr.get_kb_stats(kb)


# ====================================
# KB Metadata Fields (4 endpoints)
# ====================================


@router.post(
    "/{kb_id}/metadata",
    summary="Create metadata field",
    response_model=MetadataFieldResponse,
    status_code=201,
    responses=error_responses(401, 404, 409, 422, 500),
)
async def create_metadata_field(
    kb_id: str,
    request: MetadataFieldCreateRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Create a custom metadata field for a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    return await mgr.create_metadata_field(kb, request.name, request.field_type.value)


@router.get(
    "/{kb_id}/metadata",
    summary="List metadata fields",
    responses=error_responses(401, 404, 500),
)
async def list_metadata_fields(
    kb_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """List all custom metadata fields for a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    fields = await mgr.list_metadata_fields(kb)
    return {"fields": fields}


@router.patch(
    "/{kb_id}/metadata/{field_id}",
    summary="Update metadata field",
    response_model=MetadataFieldResponse,
    responses=error_responses(401, 404, 409, 422, 500),
)
async def update_metadata_field(
    kb_id: str,
    field_id: str,
    request: MetadataFieldUpdateRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Rename a metadata field."""
    kb = mgr.get_kb(kb_id)
    return await mgr.update_metadata_field(kb, field_id, request.name)


@router.delete(
    "/{kb_id}/metadata/{field_id}",
    summary="Delete metadata field",
    response_model=DeleteResponse,
    responses=error_responses(401, 404, 500),
)
async def delete_metadata_field(
    kb_id: str,
    field_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Delete a metadata field and all associated values."""
    kb = mgr.get_kb(kb_id)
    await mgr.delete_metadata_field(kb, field_id)
    return {"status": "deleted", "id": field_id}


# ====================================
# KB-scoped Documents (9 endpoints)
# ====================================


@router.post(
    "/{kb_id}/documents",
    summary="Upload document to KB",
    response_model=DocumentUploadResponse,
    status_code=201,
    responses=error_responses(400, 401, 404, 422, 500),
)
async def upload_document_to_kb(
    kb_id: str,
    file: UploadFile = File(..., description="The document file to upload."),
    metadata: Optional[str] = Form(None, description="Optional JSON metadata string."),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Upload a document into a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    content = await file.read()
    validate_upload_size(content)
    safe_name = sanitize_filename(file.filename)
    parsed_metadata = None
    if metadata:
        try:
            parsed_metadata = json.loads(metadata)
        except json.JSONDecodeError:
            pass

    doc_info = await mgr.save_upload(kb, safe_name, content, metadata=parsed_metadata)

    return DocumentUploadResponse(
        id=doc_info["id"],
        filename=doc_info["filename"],
        content_type=file.content_type,
        size_bytes=doc_info["size_bytes"],
        status=DocumentStatus.UPLOADED,
        parser="hybrid",
        created_at=doc_info["created_at"],
    )


@router.post(
    "/{kb_id}/documents/zip",
    summary="Upload compressed document to KB",
    response_model=list[DocumentUploadResponse],
    status_code=201,
    responses=error_responses(400, 401, 404, 422, 500),
)
async def kb_zip_document_upload(
    kb_id: str,
    file: UploadFile = File(..., description="Compressed file (.zip, .tar, .tar.gz, .gz)"),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
   
    kb = mgr.get_kb(kb_id)
    content = await file.read()
    
   
    validate_upload_size(content)
    
    
    extracted_files = extract_archive_contents(file.filename, content)

    responses = []


    for fname, file_bytes in extracted_files:
     
        validate_upload_size(file_bytes)
        
        safe_name = sanitize_filename(fname)
        doc_info = await mgr.save_upload(kb, safe_name, file_bytes)

        responses.append(
            DocumentUploadResponse(
                id=doc_info["id"],
                filename=doc_info["filename"],
                content_type="application/octet-stream",
                size_bytes=doc_info["size_bytes"],
                status=DocumentStatus.UPLOADED,
                parser="text",
                created_at=doc_info["created_at"],
            )
        )

    return responses

@router.post(
    "/{kb_id}/Fetch_files",
    summary="Fetch documents urls from S3 bucket",
    response_model=list[DocumentUploadResponse],
    status_code=201,
)
async def fetch_s3_documents(
    kb_id: str,
    config: S3ConfigRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    
    return await process_s3_fetch(kb_id, config, mgr)
 
 
@router.patch(
    "/{kb_id}/Update_config",
    summary="Update config",
)
async def update_kb_config(
    kb_id: str,
    config: S3ConfigRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
 
    kb = mgr.get_kb(kb_id)
 
    async with mgr._get_session() as session:
 
        kb_row = await session.get(KnowledgebaseRow, kb_id)
 
        if not kb_row:
            raise ValueError("Knowledgebase not found")
 
        # update config
        kb_row.config = config.model_dump()
 
        await session.commit()
 
    return {"message": "KB config updated successfully"}


@router.get(
    "/{kb_id}/documents",
    summary="List KB documents",
    responses=error_responses(401, 404, 500),
)
async def list_documents_in_kb(
    kb_id: str,
    status: Optional[str] = Query(None, description="Filter by status: uploaded, processing, ready, or failed."),
    enabled: Optional[bool] = Query(None, description="Filter by enabled state."),
    search: Optional[str] = Query(None, description="Search by filename (case-insensitive substring match)."),
    sort_by: str = Query("created_at", description="Sort field: created_at, filename, word_count, size_bytes, retrieval_count, status."),
    sort_order: str = Query("desc", description="Sort direction: 'asc' or 'desc'."),
    page: int = Query(1, ge=1, description="Page number (1-indexed)."),
    page_size: int = Query(20, ge=1, le=100, description="Items per page (1-100)."),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """List documents in a knowledgebase with filtering, search, and sorting."""
    kb = mgr.get_kb(kb_id)
    documents, total = await mgr.list_documents(
        kb,
        status=status,
        enabled=enabled,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
    )

    # Map statuses for fallback (non-DB) paths
    for doc in documents:
        doc["status"] = _map_status(doc.get("status", "unknown"))

    return {
        "documents": documents,
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total_count": total,
            "total_pages": (total + page_size - 1) // page_size if total > 0 else 0,
            "has_next": (page * page_size) < total,
            "has_prev": page > 1,
        },
    }


@router.post(
    "/{kb_id}/documents/metadata",
    summary="Batch set document metadata",
    response_model=BatchMetadataResponse,
    responses=error_responses(401, 404, 422, 500),
)
async def batch_set_document_metadata(
    kb_id: str,
    request: BatchMetadataRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Set metadata values across multiple documents."""
    kb = mgr.get_kb(kb_id)
    metadata_list = [item.model_dump() for item in request.metadata]
    result = await mgr.batch_set_metadata(kb, request.document_ids, metadata_list)
    return result


@router.post(
    "/{kb_id}/documents/bulk",
    summary="Bulk document action",
    response_model=BulkDocumentActionResponse,
    responses=error_responses(400, 401, 404, 422, 500),
)
async def bulk_document_action(
    kb_id: str,
    request: BulkDocumentActionRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Perform bulk enable/disable/delete on documents."""
    kb = mgr.get_kb(kb_id)
    if request.action not in ("enable", "disable", "delete"):
        return JSONResponse(
            status_code=400,
            content={"error": {"message": f"Invalid action: {request.action}. Must be 'enable', 'disable', or 'delete'."}},
        )
    result = await mgr.bulk_document_action(kb, request.document_ids, request.action)
    return result


@router.get(
    "/{kb_id}/documents/{doc_id}",
    summary="Get KB document details",
    responses=error_responses(401, 404, 500),
)
async def get_document_in_kb(
    kb_id: str,
    doc_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Get document details within a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    status = await mgr.get_document_status(kb, doc_id)
    return status


@router.patch(
    "/{kb_id}/documents/{doc_id}",
    summary="Update KB document",
    responses=error_responses(401, 404, 422, 500),
)
async def update_document_in_kb(
    kb_id: str,
    doc_id: str,
    request: DocumentUpdateRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Update document metadata (enable/disable, chunking mode)."""
    kb = mgr.get_kb(kb_id)
    fields = request.model_dump(exclude_none=True)
    if not fields:
        return await mgr.get_document_status(kb, doc_id)
    return await mgr.update_document(kb, doc_id, **fields)


@router.get(
    "/{kb_id}/documents/{doc_id}/metadata",
    summary="Get document metadata",
    response_model=DocumentMetadataResponse,
    responses=error_responses(401, 404, 500),
)
async def get_document_metadata(
    kb_id: str,
    doc_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Get all custom metadata values for a document."""
    kb = mgr.get_kb(kb_id)
    return await mgr.get_document_metadata(kb, doc_id)


@router.put(
    "/{kb_id}/documents/{doc_id}/metadata",
    summary="Set document metadata",
    responses=error_responses(401, 404, 422, 500),
)
async def set_document_metadata(
    kb_id: str,
    doc_id: str,
    request: DocumentMetadataSetRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Set metadata values on a document."""
    kb = mgr.get_kb(kb_id)
    metadata_list = [item.model_dump() for item in request.metadata]
    return await mgr.set_document_metadata(kb, doc_id, metadata_list)


@router.post(
    "/{kb_id}/documents/{doc_id}/process",
    summary="Process KB document",
    response_model=DocumentProcessResponse,
    status_code=202,
    responses=error_responses(401, 404, 409, 500),
)
async def process_document_in_kb(
    kb_id: str,
    doc_id: str,
    request: Optional[DocumentProcessRequest] = None,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Start processing a document in a knowledgebase."""
    kb = mgr.get_kb(kb_id)
 
    # get document from repository
    async with mgr._get_session() as session:
        repo = DocumentRepository(session)
        doc = await repo.get_by_id(doc_id)
        storage_type = doc.storage_type
 
    if not doc:
        raise DocumentNotFoundError(doc_id)
 
    file_path = doc.file_path
    if not file_path:
        raise DocumentNotFoundError(doc_id)

    parse_method = request.parse_method if request else "auto"
    mgr.start_processing(
        kb,
        doc_id,
        file_path,
        storage_type,
        parse_method=parse_method
    )

    return DocumentProcessResponse(
        id=doc_id,
        status=DocumentStatus.PROCESSING,
        message="Document processing started",
    )


@router.post(
    "/{kb_id}/documents/{doc_id}/retry",
    summary="Retry failed KB document",
    response_model=DocumentProcessResponse,
    status_code=202,
    responses=error_responses(401, 404, 500),
)
async def retry_document_in_kb(
    kb_id: str,
    doc_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Reset a failed document and re-trigger processing within a KB."""
 
    kb = mgr.get_kb(kb_id)
 
    # get document from repository
    async with mgr._get_session() as session:
        repo = DocumentRepository(session)
        doc = await repo.get_by_id(doc_id)
 
    if not doc:
        raise DocumentNotFoundError(doc_id)
 
    file_path = doc.file_path
    print(f"Retrying document {doc_id} with file path: {file_path}")
    storage_type = doc.storage_type
 
    if not file_path:
        raise DocumentNotFoundError(doc_id)
 
    mgr.start_processing(
        kb,
        doc_id,
        file_path,
        storage_type,
        parse_method="auto"
    )
 
    return DocumentProcessResponse(
        id=doc_id,
        status=DocumentStatus.PROCESSING,
        message="Document reprocessing started",
    )


@router.delete(
    "/{kb_id}/documents/{doc_id}",
    summary="Delete KB document",
    response_model=DeleteResponse,
    responses=error_responses(401, 404, 500),
)
async def delete_document_from_kb(
    kb_id: str,
    doc_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Delete a document from a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    await mgr.delete_document(kb, doc_id)
    return {"status": "deleted", "id": doc_id}


@router.post(
    "/{kb_id}/documents/text",
    summary="Insert text into KB",
    response_model=TextInsertResponse,
    status_code=201,
    responses=error_responses(401, 404, 422, 500, 503),
)
async def insert_text_to_kb(
    kb_id: str,
    request: TextInsertRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Insert raw text into a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    doc_id = await mgr.insert_text(kb, request.text, metadata=request.metadata)
    return TextInsertResponse(
        id=doc_id,
        status=DocumentStatus.PROCESSING,
        content_length=len(request.text),
        source=request.source,
    )


# ====================================
# KB-scoped Queries (4 endpoints)
# ====================================


@router.post(
    "/{kb_id}/query",
    summary="Query a knowledgebase",
    response_model=QueryResponse,
    responses=error_responses(401, 404, 422, 500, 503),
)
async def query_kb(
    kb_id: str,
    request: QueryRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Execute a RAG query against a knowledgebase."""
    kb = mgr.get_kb(kb_id)

    kwargs = {}
    if request.top_k is not None:
        kwargs["top_k"] = request.top_k
    if request.conversation_history:
        kwargs["conversation_history"] = [msg.model_dump() for msg in request.conversation_history]
    if request.system_prompt:
        kwargs["system_prompt"] = request.system_prompt

    metadata_filters = [f.model_dump() for f in request.metadata_filters] if request.metadata_filters else None
    result = await mgr.query(kb, request.query, mode=request.mode, metadata_filters=metadata_filters, **kwargs)

    return QueryResponse(
        response=result["response"],
        mode=request.mode,
        knowledgebase_id=kb_id,
        metadata=result.get("filter_metadata", {}),
    )


@router.post(
    "/{kb_id}/query/stream",
    summary="Query KB (streaming)",
    responses={
        200: {
            "description": "NDJSON stream of response chunks.",
            "content": {
                "application/x-ndjson": {
                    "schema": StreamChunk.model_json_schema(),
                },
            },
        },
        **error_responses(401, 404, 500, 503),
    },
)
async def query_kb_stream(
    kb_id: str,
    request: QueryRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Execute a streaming RAG query against a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    metadata_filters = [f.model_dump() for f in request.metadata_filters] if request.metadata_filters else None

    async def generate():
        async for chunk in mgr.query_stream(kb, request.query, mode=request.mode, metadata_filters=metadata_filters):
            yield json.dumps({"chunk": chunk}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@router.post(
    "/{kb_id}/query/context",
    summary="Get KB retrieval context",
    responses=error_responses(401, 404, 500, 503),
)
async def query_kb_context(
    kb_id: str,
    request: QueryRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Get retrieval context from a knowledgebase without LLM generation."""
    kb = mgr.get_kb(kb_id)
    metadata_filters = [f.model_dump() for f in request.metadata_filters] if request.metadata_filters else None
    result = await mgr.query_context_only(kb, request.query, mode=request.mode, metadata_filters=metadata_filters)
    return {
        "context": result["context"],
        "mode": request.mode,
        "knowledgebase_id": kb_id,
        "metadata": result.get("filter_metadata", {}),
    }


@router.post(
    "/{kb_id}/query/multimodal",
    summary="Multimodal KB query",
    response_model=QueryResponse,
    responses=error_responses(401, 404, 422, 500, 503),
)
async def query_kb_multimodal(
    kb_id: str,
    request: MultimodalQueryRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Execute a multimodal query against a knowledgebase."""
    kb = mgr.get_kb(kb_id)
    multimodal_content = [item.model_dump(exclude_none=True) for item in request.multimodal_content]
    mode = request.mode.value
    metadata_filters = [f.model_dump() for f in request.metadata_filters] if request.metadata_filters else None

    result = await mgr.query_multimodal(
        kb, request.query, multimodal_content=multimodal_content, mode=mode,
        metadata_filters=metadata_filters,
    )
    return QueryResponse(
        response=result["response"],
        mode=mode,
        knowledgebase_id=kb_id,
        metadata=result.get("filter_metadata", {}),
    )


@router.post(
    "/{kb_id}/query/vlm",
    summary="VLM-enhanced KB query",
    response_model=VLMQueryResponse,
    responses=error_responses(401, 404, 422, 500, 503),
)
async def query_kb_vlm(
    kb_id: str,
    request: VLMQueryRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """VLM-enhanced query against a KB — auto-detects images in retrieval context."""
    kb = mgr.get_kb(kb_id)

    kwargs = {}
    if request.system_prompt:
        kwargs["system_prompt"] = request.system_prompt

    result = await mgr.query_vlm(kb, request.query, mode=request.mode.value, **kwargs)

    return VLMQueryResponse(
        response=result["response"],
        vlm_enhanced=True,
        mode=request.mode.value,
        knowledgebase_id=kb_id,
        metadata=result.get("filter_metadata", {}),
    )
