"""Document management and processing operations for knowledgebases."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
import boto3
import os
from urllib.parse import urlparse, unquote
import tempfile
from inforag.middleware.s3 import S3Connector
from inforag.db.models import KnowledgebaseRow
 
from inforag.db.repositories import DocumentRepository
from inforag.exceptions import DocumentNotFoundError, UnsupportedFileTypeError
from inforag.services.kb_manager import (
    AUTO_VLM_FALLBACK_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    VLM_EXTRACTION_PROMPT,
    VLM_FALLBACK_EXTENSIONS,
    VLM_IMAGE_EXTENSIONS,
    VLM_PDF_EXTENSIONS,
    VLM_SUPPORTED_EXTENSIONS,
    _RENDER_DRAWING_THRESHOLD,
    _VLM_CONCURRENCY,
    _normalize_parser_mode,
)

if TYPE_CHECKING:
    from inforag.services.kb_manager import KBInstance, KnowledgebaseManager

logger = logging.getLogger(__name__)


class DocumentManager:
    """Manages document upload, processing, and CRUD for knowledgebases."""

    def __init__(self, mgr: KnowledgebaseManager) -> None:
        self._mgr = mgr

    # --- Document CRUD ---

    async def get_document_count(self, kb: KBInstance) -> int:
        """Count documents in a KB."""
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                repo = DocumentRepository(session)
                return await repo.count_by_kb(kb.kb_id)

        # Fallback: count from upload dir
        if kb.upload_dir.exists():
            return sum(1 for d in kb.upload_dir.iterdir() if d.is_dir())
        return 0

    async def save_upload(
        self, kb: KBInstance, filename: str, content: bytes,
        batch_id: str | None = None, chunking_mode: str = "general",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save an uploaded file into the KB's upload dir and record in DB."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(ext)
   
        storage_type = getattr(kb, "storage_type")
        doc_id = self._mgr._generate_doc_id(filename)
        print("STORAGE TYPE:", storage_type)
        # -------- S3 STORAGE --------
        if storage_type == "s3":
 
            session = boto3.Session(profile_name=os.getenv("AWS_PROFILE"))
            s3_upload = session.client("s3")
 
            logging.info(f"Uploading document {filename} to S3")
 
            bucket_name = os.getenv("AWS_BUCKET_NAME")
            key = f"{kb.kb_id}/{doc_id}/{filename}"
 
            s3_upload.put_object(
                Bucket=bucket_name,
                Key=key,
                Body=content
            )
 
            file_path = f"s3://{bucket_name}/{key}"
            storage="s3_upload"
 
        # -------- LOCAL STORAGE --------
        elif storage_type == "local":
 
            doc_dir = kb.upload_dir / doc_id
            doc_dir.mkdir(parents=True, exist_ok=True)
            file_path = doc_dir / filename
            file_path.write_bytes(content)
            storage="local"
 
        # Persist to DB
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                repo = DocumentRepository(session)
                await repo.create(
                    id=doc_id,
                    kb_id=kb.kb_id,
                    filename=filename,
                    storage_type=storage,
                    file_path=str(file_path),
                    content_type=None,
                    size_bytes=len(content),
                    batch_id=batch_id,
                    chunking_mode=chunking_mode,
                )
                await session.commit()

        # If manual metadata was provided, sync it to the DB as well
        if metadata:
            fields_res = await self._mgr._metadata.list_metadata_fields(kb)
            name_to_id = {f["name"]: f["id"] for f in fields_res}
            metadata_items = []
            for k, v in metadata.items():
                if k in name_to_id:
                    metadata_items.append({"field_id": name_to_id[k], "value": v})
            
            if metadata_items:
                await self._mgr._metadata.set_document_metadata(kb, doc_id, metadata_items)

        return {
            "id": doc_id,
            "filename": filename,
            "file_path": str(file_path),
            "size_bytes": len(content),
            "storage_type": storage,
            "ext": ext,
            "created_at": datetime.now(timezone.utc),
        }
        

    async def process_document(self, kb: KBInstance, doc_id: str, file_path: str,storage_type :str,  parse_method: str = "auto") -> None:
        """Process a document in the KB (background task body).

        Uses our HybridParser for parsing, then feeds the pre-parsed
        content into RAGAnything via ``insert_content_list``.  This
        bypasses RAGAnything's hardcoded DoclingParser/MineruParser
        selection in its own ``parse_document`` method.

        A per-KB semaphore limits how many documents process concurrently.
        Tasks are created immediately for tracking but block here until
        a slot is available.
        """
        temp_file_path = None
        async with kb._processing_semaphore:
            await self._mgr._ensure_rag_initialized(kb)
           
            # Atomically claim the document for processing (distributed lock).
            # If another pod already claimed it, skip processing silently.
            if self._mgr._db is not None:
                async with self._mgr._get_session() as session:
                    repo = DocumentRepository(session)
                    rows_updated = await repo.claim_for_processing(doc_id)
                    await session.commit()
                if rows_updated == 0:
                    logger.info(
                        "KB %s: document %s already claimed by another worker, skipping",
                        kb.kb_id, doc_id,
                    )
                    kb._processing_tasks.pop(doc_id, None)
                    return
            try:
                logger.info("KB %s: processing document %s", kb.kb_id, doc_id)
                binary = None
                if storage_type == "s3":
                    if storage_type == "s3":
                        async with self._mgr._get_session() as session:
 
                            kb_row = await session.get(KnowledgebaseRow, kb.kb_id)
 
                            if not kb_row:
                                raise ValueError(f"Knowledgebase {kb.kb_id} not found")
 
                            config = kb_row.config
 
                        if not config:
                            raise ValueError(f"S3 config missing for KB {kb.kb_id}")
 
                        s3_obj = S3Connector(config=config)
                        if file_path.startswith("http"):
                            parsed = urlparse(file_path)
                            key = unquote(parsed.path.lstrip("/"))
                        else:
                            key = f"{kb.kb_id}/{file_path}"
 
                        binary = await asyncio.to_thread(
                            s3_obj.get,
                            key
                        )
 
                elif storage_type == "s3_upload":
                    logging.info(f"Fetching document {file_path} from S3 for processing")
 
                    session = boto3.Session(profile_name=os.getenv("AWS_PROFILE"))
                    s3_client = session.client("s3")
 
                    bucket = os.getenv("AWS_BUCKET_NAME")
 
                    if file_path.startswith("s3://"):
                        parsed = urlparse(file_path)
                        key = parsed.path.lstrip("/")
                    else:
                        key = f"{kb.kb_id}/{file_path}"
 
                    print("S3 bucket:", bucket)
                    print("S3 key:", key)
 
                    response = await asyncio.to_thread(
                        s3_client.get_object,
                        Bucket=bucket,
                        Key=key
                    )
 
                    binary = response["Body"].read()
 
                elif storage_type == "local":
                    pass
 
                if binary:
                    parsed = urlparse(file_path)
                    clean_path = parsed.path
                    suffix = Path(clean_path).suffix
 
                    # get temp directory from .env
                    temp_dir = Path(os.getenv("TEMP_DIR", "temp"))
                    temp_dir.mkdir(parents=True, exist_ok=True)
 
                    tmp = tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix,
                        dir=temp_dir  
                    )
 
                    tmp.write(binary)
                    tmp.close()
 
                    file_path = tmp.name
                    temp_file_path = tmp.name
 
                ext = Path(file_path).suffix.lower()
                parser_mode = _normalize_parser_mode(self._mgr.settings.parser)

                # Fetch custom metadata and allowed fields for this document
                meta_res = await self._mgr._metadata.get_document_metadata(kb, doc_id)
                extra_metadata = {m["field_name"]: m["value"] for m in meta_res.get("metadata", [])}
                
                # Fetch allowed field names for the KB
                fields_res = await self._mgr._metadata.list_metadata_fields(kb)
                allowed_fields = [f["name"] for f in fields_res]

                # Plain text / markdown / CSV — read directly, skip heavy parser.
                if ext in (".txt", ".md", ".csv"):
                    text = await asyncio.to_thread(Path(file_path).read_text, "utf-8")
                    if not text.strip():
                        raise ValueError(f"Empty file: {file_path}")
                    logger.info(
                        "KB %s: direct text insert for %s (%d chars)",
                        kb.kb_id, file_path, len(text),
                    )
                    # Insert text with metadata via our wrapper.
                    # This avoids prepending JSON to the text and puts metadata
                    # in a clean separate key in the VDB.
                    extracted_meta = await kb.rag.insert_text_with_metadata(
                        text=text,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata if extra_metadata else None,
                        allowed_fields=allowed_fields
                    )
                    
                    if extracted_meta:
                        await self._sync_metadata_to_db(kb, doc_id, extracted_meta)

                elif parser_mode == "vlm" and ext in VLM_SUPPORTED_EXTENSIONS:
                    # VLM path: convert pages to images, extract text via vision model,
                    # then feed extracted text/tables through LightRAG's full pipeline.
                    image_paths = await asyncio.to_thread(
                        self._vlm_convert_to_images, file_path, str(kb.parser_output_dir),
                    )
                    content_list = await self._vlm_extract_content(image_paths, kb)

                    if not content_list:
                        raise ValueError(f"VLM extraction returned no content for {file_path}")

                    logger.info(
                        "KB %s: VLM extracted %d content blocks from %s",
                        kb.kb_id, len(content_list), file_path,
                    )
                    extracted_meta = await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata,
                        allowed_fields=allowed_fields,
                    )
                    
                    if extracted_meta:
                        await self._sync_metadata_to_db(kb, doc_id, extracted_meta)

                elif parser_mode == "vlm" and ext in VLM_FALLBACK_EXTENSIONS:
                    # VLM mode can't handle Office docs directly — fall back to text parser.
                    logger.info(
                        "KB %s: VLM mode falling back to text parser for %s",
                        kb.kb_id, file_path,
                    )
                    fallback_parser = self._mgr._get_vlm_fallback_parser()
                    content_list = await asyncio.to_thread(
                        fallback_parser.parse_document,
                        file_path,
                        "text",
                        str(kb.parser_output_dir),
                    )
                    if not content_list:
                        raise ValueError(f"Fallback parsing returned no content for {file_path}")
                    extracted_meta = await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata,
                        allowed_fields=allowed_fields,
                    )
                    
                    if extracted_meta:
                        await self._sync_metadata_to_db(kb, doc_id, extracted_meta)

                elif parser_mode == "vlm":
                    # VLM mode with unsupported extension
                    raise UnsupportedFileTypeError(
                        f"VLM parser does not support '{ext}' files. "
                        f"Supported: PDF, images ({', '.join(sorted(VLM_IMAGE_EXTENSIONS))}), "
                        f"and Office docs ({', '.join(sorted(VLM_FALLBACK_EXTENSIONS))}) via text parser fallback. "
                        f"For .doc/.html files, use PARSER=external-ocr with PaddleOCR/Docling."
                    )

                elif parser_mode == "auto-vlm" and ext in VLM_PDF_EXTENSIONS:
                    # Auto-VLM: per-page hybrid routing for PDFs.
                    await self._auto_vlm_process_pdf(file_path, kb, doc_id, metadata=extra_metadata, allowed_fields=allowed_fields)

                elif parser_mode == "auto-vlm" and ext in VLM_IMAGE_EXTENSIONS:
                    # Auto-VLM + image: route directly to VLM (same as vlm mode).
                    image_paths = [file_path]
                    content_list = await self._vlm_extract_content(image_paths, kb)
                    if not content_list:
                        raise ValueError(f"VLM extraction returned no content for {file_path}")
                    logger.info(
                        "KB %s: auto-vlm VLM extracted %d blocks from image %s",
                        kb.kb_id, len(content_list), file_path,
                    )
                    extracted_meta = await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata,
                        allowed_fields=allowed_fields,
                    )
                    
                    if extracted_meta:
                        await self._sync_metadata_to_db(kb, doc_id, extracted_meta)

                elif parser_mode == "auto-vlm" and ext in AUTO_VLM_FALLBACK_EXTENSIONS:
                    # Auto-VLM + Office doc: fall back to text parser.
                    logger.info(
                        "KB %s: auto-vlm falling back to text parser for %s",
                        kb.kb_id, file_path,
                    )
                    fallback_parser = self._mgr._get_vlm_fallback_parser()
                    content_list = await asyncio.to_thread(
                        fallback_parser.parse_document,
                        file_path,
                        "text",
                        str(kb.parser_output_dir),
                    )
                    if not content_list:
                        raise ValueError(f"Fallback parsing returned no content for {file_path}")
                    extracted_meta = await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata,
                        allowed_fields=allowed_fields,
                    )
                    
                    if extracted_meta:
                        await self._sync_metadata_to_db(kb, doc_id, extracted_meta)

                elif parser_mode == "auto-vlm":
                    # Auto-VLM with unsupported extension
                    raise UnsupportedFileTypeError(
                        f"auto-vlm parser does not support '{ext}' files. "
                        f"Supported: PDF, images ({', '.join(sorted(VLM_IMAGE_EXTENSIONS))}), "
                        f"and Office docs ({', '.join(sorted(AUTO_VLM_FALLBACK_EXTENSIONS))}) via text parser fallback. "
                        f"For .doc/.html files, use PARSER=external-ocr with PaddleOCR/Docling."
                    )

                else:
                    # text / external-ocr: Parse with HybridParser (runs in a thread
                    # because PaddleOCR / Docling parsing is CPU-heavy).
                    if self._mgr._shared_parser is None:
                        self._mgr._shared_parser = self._mgr._create_parser()
                    content_list = await asyncio.to_thread(
                        self._mgr._shared_parser.parse_document,
                        file_path,
                        parse_method,
                        str(kb.parser_output_dir),
                    )

                    if not content_list:
                        raise ValueError(f"Parsing returned no content for {file_path}")

                    logger.info(
                        "KB %s: parsed %d content blocks from %s",
                        kb.kb_id, len(content_list), file_path,
                    )

                    # Insert pre-parsed content into RAGAnything.
                    extracted_meta = await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata,
                        allowed_fields=allowed_fields,
                    )

                    if extracted_meta:
                        await self._sync_metadata_to_db(kb, doc_id, extracted_meta)

                logger.info("KB %s: document %s processed", kb.kb_id, doc_id)

                # Invalidate graph stats cache after new content insertion
                kb._graph_stats_cache = None

                # Update status to ready in DB
                if self._mgr._db is not None:
                    async with self._mgr._get_session() as session:
                        repo = DocumentRepository(session)
                        await repo.update_status(doc_id, "ready")
                        await session.commit()
            except Exception as e:
                logger.error("KB %s: document %s failed: %s", kb.kb_id, doc_id, e)
                # Update status to failed in DB
                if self._mgr._db is not None:
                    async with self._mgr._get_session() as session:
                        repo = DocumentRepository(session)
                        await repo.update_status(doc_id, "failed", error_message=str(e))
                        await session.commit()
                raise
            finally:
                kb._processing_tasks.pop(doc_id, None)
                if temp_file_path:
                    try:
                        os.remove(temp_file_path)
                    except Exception:
                        logger.warning("Failed to delete temp file %s", temp_file_path)

    def start_processing(self, kb: KBInstance, doc_id: str, file_path: str,storage_type :str, parse_method: str = "auto") -> None:
        """Fire-and-forget document processing."""
        if doc_id in kb._processing_tasks:
            task = kb._processing_tasks[doc_id]
            if not task.done():
                from inforag.exceptions import DocumentAlreadyProcessingError
                raise DocumentAlreadyProcessingError(doc_id)

        task = asyncio.create_task(self.process_document(kb, doc_id, file_path,storage_type, parse_method))
        kb._processing_tasks[doc_id] = task

    async def _sync_metadata_to_db(self, kb: KBInstance, doc_id: str, metadata_dict: dict[str, Any]) -> None:
        """Sync extracted metadata back to the SQL database."""
        if not metadata_dict:
            return
            
        fields_res = await self._mgr._metadata.list_metadata_fields(kb)
        name_to_id = {f["name"]: f["id"] for f in fields_res}
        
        metadata_items = []
        for k, v in metadata_dict.items():
            if k in name_to_id:
                metadata_items.append({"field_id": name_to_id[k], "value": v})
            else:
                # Dynamically create field if it doesn't exist? 
                # For now, let's only sync fields that are defined in the KB.
                pass
                
        if metadata_items:
            await self._mgr._metadata.set_document_metadata(kb, doc_id, metadata_items)

    async def get_document_status(self, kb: KBInstance, doc_id: str) -> dict[str, Any]:
        """Get processing status for a document in the KB."""
        # Check DB first
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                repo = DocumentRepository(session)
                row = await repo.get_by_kb_and_id(kb.kb_id, doc_id)
                if row is not None:
                    return {
                        "doc_id": row.id,
                        "status": row.status,
                        "content_length": row.content_length,
                        "chunks_count": row.chunks_count,
                        "error_message": row.error_message,
                    }

        # Fallback: check in-memory processing tasks
        if doc_id in kb._processing_tasks:
            task = kb._processing_tasks[doc_id]
            if not task.done():
                return {"doc_id": doc_id, "status": "processing"}
            if task.exception():
                return {"doc_id": doc_id, "status": "failed", "error_message": str(task.exception())}

        # Fallback: check upload directory
        doc_dir = kb.upload_dir / doc_id
        if doc_dir.exists():
            return {"doc_id": doc_id, "status": "uploaded"}

        raise DocumentNotFoundError(doc_id)

    async def list_documents(
        self,
        kb: KBInstance,
        status: str | None = None,
        enabled: bool | None = None,
        search: str | None = None,
        sort_by: str = "created_at",
        sort_order: str = "desc",
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """List documents in a KB with filtering, search, sorting, and pagination.

        Returns (documents, total_count).
        """
        # Use DB if available
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                repo = DocumentRepository(session)
                rows, total = await repo.list_by_kb(
                    kb.kb_id,
                    status=status,
                    enabled=enabled,
                    search=search,
                    sort_by=sort_by,
                    sort_order=sort_order,
                    page=page,
                    page_size=page_size,
                )
                documents = [
                    {
                        "id": row.id,
                        "filename": row.filename,
                        "status": row.status,
                        "content_type": row.content_type,
                        "size_bytes": row.size_bytes,
                        "content_length": row.content_length,
                        "chunks_count": row.chunks_count,
                        "word_count": row.word_count,
                        "retrieval_count": row.retrieval_count,
                        "enabled": row.enabled,
                        "chunking_mode": row.chunking_mode,
                        "parser": row.parser,
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                    }
                    for row in rows
                ]
                return documents, total

        # Fallback: LightRAG doc_status (no search/sort/enabled support)
        documents: list[dict[str, Any]] = []
        if kb._initialized and kb.rag and kb.rag.lightrag:
            try:
                doc_status_store = kb.rag.lightrag.doc_status
                all_docs = await doc_status_store.get_all()
                for doc_id_key, doc_data in all_docs.items():
                    documents.append({
                        "id": doc_id_key,
                        "filename": doc_data.get("file_path", doc_id_key),
                        "status": doc_data.get("status", "unknown"),
                        "content_length": doc_data.get("content_length"),
                        "chunks_count": doc_data.get("chunks_count"),
                        "created_at": doc_data.get("created_at"),
                        "updated_at": doc_data.get("updated_at"),
                    })
                return documents, len(documents)
            except Exception:
                pass

        # Fallback: scan upload dir
        if kb.upload_dir.exists():
            for doc_dir in kb.upload_dir.iterdir():
                if doc_dir.is_dir():
                    files = list(doc_dir.iterdir())
                    filename = files[0].name if files else doc_dir.name
                    documents.append({
                        "id": doc_dir.name,
                        "filename": filename,
                        "status": "uploaded",
                    })
        return documents, len(documents)

    async def update_document(self, kb: KBInstance, doc_id: str, **fields) -> dict[str, Any]:
        """Update document metadata (e.g. enabled, chunking_mode)."""
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                repo = DocumentRepository(session)
                row = await repo.get_by_kb_and_id(kb.kb_id, doc_id)
                if row is None:
                    raise DocumentNotFoundError(doc_id)
                updated = await repo.update(doc_id, **fields)
                await session.commit()
                return {
                    "id": updated.id,
                    "filename": updated.filename,
                    "status": updated.status,
                    "enabled": updated.enabled,
                    "chunking_mode": updated.chunking_mode,
                    "word_count": updated.word_count,
                    "retrieval_count": updated.retrieval_count,
                    "updated_at": updated.updated_at.isoformat() if updated.updated_at else None,
                }
        raise DocumentNotFoundError(doc_id)

    async def bulk_document_action(
        self, kb: KBInstance, doc_ids: list[str], action: str,
    ) -> dict[str, Any]:
        """Perform a bulk action (enable/disable/delete) on documents."""
        if self._mgr._db is None:
            return {"action": action, "affected_count": 0, "document_ids": []}

        async with self._mgr._get_session() as session:
            repo = DocumentRepository(session)
            if action == "enable":
                count = await repo.bulk_update_enabled(kb.kb_id, doc_ids, True)
            elif action == "disable":
                count = await repo.bulk_update_enabled(kb.kb_id, doc_ids, False)
            elif action == "delete":
                count = await repo.bulk_delete(kb.kb_id, doc_ids)
            else:
                raise ValueError(f"Invalid action: {action}")
            await session.commit()

        return {
            "action": action,
            "affected_count": count,
            "document_ids": doc_ids[:count] if count < len(doc_ids) else doc_ids,
        }

    async def get_kb_stats(self, kb: KBInstance) -> dict[str, Any]:
        """Get aggregate statistics for a KB's documents."""
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                repo = DocumentRepository(session)
                return await repo.get_kb_stats(kb.kb_id)
        # Fallback
        return {
            "total_documents": 0,
            "total_words": 0,
            "status_counts": {},
            "enabled_count": 0,
            "disabled_count": 0,
        }

    async def delete_document(self, kb: KBInstance, doc_id: str) -> None:
        """Delete a document from the KB."""
        if doc_id in kb._processing_tasks:
            task = kb._processing_tasks.pop(doc_id)
            if not task.done():
                task.cancel()

        if kb._initialized and kb.rag and kb.rag.lightrag:
            try:
                await kb.rag.lightrag.adelete_by_doc(doc_id)
            except Exception as e:
                logger.warning("Error deleting doc %s from KB %s: %s", doc_id, kb.kb_id, e)

        # Delete from DB
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                repo = DocumentRepository(session)
                await repo.delete(doc_id)
                await session.commit()

        doc_dir = kb.upload_dir / doc_id
        if doc_dir.exists():
            shutil.rmtree(doc_dir, ignore_errors=True)

    async def insert_text(self, kb: KBInstance, text: str, metadata: dict[str, Any] | None = None) -> str:
        """Insert raw text into the KB with metadata extraction support."""
        await self._mgr._ensure_rag_initialized(kb)
        doc_id = self._mgr._generate_doc_id("text_input")

        # Fetch allowed field names for the KB to enable extraction
        fields_res = await self._mgr._metadata.list_metadata_fields(kb)
        allowed_fields = [f["name"] for f in fields_res]

        # Use our CustomRAGAnything wrapper to ensure custom metadata extraction
        # and list-of-dicts formatting in the vector store.
        extracted_meta = await kb.rag.insert_text_with_metadata(
            text=text,
            file_path="text_input",
            doc_id=doc_id,
            metadata=metadata,
            allowed_fields=allowed_fields
        )
        
        if extracted_meta:
            await self._sync_metadata_to_db(kb, doc_id, extracted_meta)

        # Record in DB
        if self._mgr._db is not None:
            async with self._mgr._get_session() as session:
                repo = DocumentRepository(session)
                await repo.create(
                    id=doc_id,
                    kb_id=kb.kb_id,
                    filename="text_input",
                    status="ready",
                    size_bytes=len(text.encode("utf-8")),
                    word_count=len(text.split()),
                )
                await session.commit()

        # If manual metadata was provided, sync it to the DB as well
        if metadata:
            metadata_items = []
            # We need to find the field_ids for these names
            name_to_id = {f["name"]: f["id"] for f in fields_res}
            for k, v in metadata.items():
                if k in name_to_id:
                    metadata_items.append({"field_id": name_to_id[k], "value": v})
            
            if metadata_items:
                await self._mgr._metadata.set_document_metadata(kb, doc_id, metadata_items)

        return doc_id

    # --- VLM Parser Methods ---

    @staticmethod
    def _vlm_convert_to_images(file_path: str, output_dir: str) -> list[str]:
        """Convert a PDF to page images or return image file path directly.

        PDF pages are rendered at 200 DPI via PyMuPDF (fitz).
        Image files are returned as-is (already images).

        Returns list of image file paths (as strings).
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext in VLM_IMAGE_EXTENSIONS:
            return [str(path)]

        # PDF → page images via PyMuPDF
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError(
                "VLM parser requires PyMuPDF for PDF processing. "
                "Install with: pip install 'inforag[vlm]'"
            )

        doc = fitz.open(str(path))
        image_paths: list[str] = []
        vlm_dir = Path(output_dir) / "vlm_pages"
        vlm_dir.mkdir(parents=True, exist_ok=True)

        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                # Render at 400 DPI (default is 72, so zoom = 400/72 ≈ 5.56)
                zoom = 400.0 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat)
                img_path = vlm_dir / f"{path.stem}_page_{page_idx}.png"
                pix.save(str(img_path))
                image_paths.append(str(img_path))
        finally:
            doc.close()

        logger.info("VLM: converted %s → %d page images", path.name, len(image_paths))
        return image_paths

    async def _vlm_extract_content(self, image_paths: list[str], kb: KBInstance) -> list[dict]:
        """Extract text and tables from page images using the vision model.

        Calls the configured vision model for each page image, parses JSON responses,
        and returns a standard content_list compatible with RAGAnything's insert_content_list.
        """
        sem = asyncio.Semaphore(_VLM_CONCURRENCY)
        content_list: list[dict] = []
        lock = asyncio.Lock()

        async def _extract_page(idx: int, img_path: str) -> None:
            async with sem:
                result = await self._vlm_call_vision(img_path, kb)
                blocks: list[dict] = []

                text = result.get("text_content", "").strip()
                if text:
                    blocks.append({
                        "type": "text",
                        "text": text,
                        "page_idx": idx,
                    })

                for table in result.get("tables", []):
                    md = table.get("markdown", "").strip()
                    if md:
                        blocks.append({
                            "type": "table",
                            "table_body": md,
                            "table_caption": [],
                            "table_footnote": [],
                            "img_path": "",
                            "page_idx": idx,
                        })

                async with lock:
                    content_list.extend(blocks)

        tasks = [_extract_page(i, p) for i, p in enumerate(image_paths)]
        await asyncio.gather(*tasks)

        # Sort by page index to maintain document order
        content_list.sort(key=lambda b: b.get("page_idx", 0))
        return content_list

    async def _vlm_call_vision(self, image_path: str, kb: KBInstance) -> dict:
        """Call the vision model with a page image and return parsed JSON.

        Constructs OpenAI-format multimodal messages and passes them via the
        ``messages=`` kwarg override in ``openai_complete_if_cache``.
        """
        from lightrag.llm.openai import openai_complete_if_cache

        # Read and base64-encode the image
        img_bytes = await asyncio.to_thread(Path(image_path).read_bytes)
        b64 = base64.b64encode(img_bytes).decode("utf-8")

        # Determine MIME type from extension
        ext = Path(image_path).suffix.lower()
        mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".bmp": "image/bmp", ".tiff": "image/tiff", ".tif": "image/tiff"}
        mime = mime_map.get(ext, "image/png")

        # Build multimodal messages (OpenAI vision format)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_EXTRACTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]

        api_key = kb.llm_api_key or self._mgr.settings.vision_api_key or self._mgr.settings.llm_api_key
        base_url = kb.llm_api_base or self._mgr.settings.vision_api_base or self._mgr.settings.llm_api_base
        model = self._mgr.settings.vision_model

        # Use the messages= kwarg override (openai_complete_if_cache line 315)
        response = await openai_complete_if_cache(
            model,
            "",  # prompt is unused when messages= is provided
            system_prompt=None,
            history_messages=[],
            api_key=api_key,
            base_url=base_url,
            messages=messages,
        )

        # Parse JSON from model response
        return self._vlm_parse_response(response, image_path)

    @staticmethod
    def _vlm_parse_response(response: str, image_path: str) -> dict:
        """Parse the VLM JSON response, handling common formatting issues."""
        text = response.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            # Remove opening fence (```json or ```)
            first_nl = text.index("\n") if "\n" in text else len(text)
            text = text[first_nl + 1:]
            if text.endswith("```"):
                text = text[:-3].strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            logger.warning(
                "VLM response for %s is not valid JSON, treating as raw text",
                Path(image_path).name,
            )
            return {"text_content": response.strip(), "tables": []}

        if not isinstance(parsed, dict):
            return {"text_content": str(parsed), "tables": []}

        return parsed

    # --- Auto-VLM Parser Methods ---

    async def _auto_vlm_process_pdf(
        self, file_path: str, kb: KBInstance, doc_id: str, 
        metadata: dict[str, Any] | None = None,
        allowed_fields: list[str] | None = None,
    ) -> None:
        """Process a PDF using auto-vlm: text-only pages via pdfplumber, image pages via VLM.

        1. Detect which pages contain images (using configured detection mode).
        2. Extract text-only pages with pdfplumber.
        3. Render image pages to PNG and extract via VLM.
        4. Merge all content blocks sorted by page index.
        5. Insert merged content via RAGAnything.
        """
        detection = self._mgr.settings.auto_vlm_detection

        # Detect pages with images
        if detection == "render":
            image_page_indices = await asyncio.to_thread(
                self._detect_image_pages_render, file_path,
            )
        else:
            image_page_indices = await asyncio.to_thread(
                self._detect_image_pages_embedded, file_path,
            )

        # Determine total page count and text-only page indices
        total_pages = await asyncio.to_thread(self._get_pdf_page_count, file_path)
        all_indices = set(range(total_pages))
        text_page_indices = all_indices - image_page_indices

        logger.info(
            "KB %s: auto-vlm detected %d text pages, %d image pages in %s (detection=%s)",
            kb.kb_id, len(text_page_indices), len(image_page_indices),
            Path(file_path).name, detection,
        )

        content_list: list[dict] = []

        # Extract text-only pages with pdfplumber
        if text_page_indices:
            text_content = await asyncio.to_thread(
                self._auto_vlm_extract_text_pages, file_path, text_page_indices,
            )
            content_list.extend(text_content)

        # Render image pages to PNG and extract via VLM
        if image_page_indices:
            rendered_paths = await asyncio.to_thread(
                self._auto_vlm_render_pages, file_path,
                sorted(image_page_indices), str(kb.parser_output_dir),
            )
            # Map rendered images back to original page indices
            vlm_content = await self._vlm_extract_content(rendered_paths, kb)
            # Fix page indices: _vlm_extract_content uses 0-based local index,
            # but we need the original page index.
            sorted_image_pages = sorted(image_page_indices)
            for block in vlm_content:
                local_idx = block.get("page_idx", 0)
                if local_idx < len(sorted_image_pages):
                    block["page_idx"] = sorted_image_pages[local_idx]

            content_list.extend(vlm_content)

        if not content_list:
            raise ValueError(f"auto-vlm extraction returned no content for {file_path}")

        # Sort by page index to maintain document order
        content_list.sort(key=lambda b: b.get("page_idx", 0))

        logger.info(
            "KB %s: auto-vlm extracted %d content blocks from %s",
            kb.kb_id, len(content_list), file_path,
        )
        extracted_meta = await kb.rag.insert_content_list(
            content_list=content_list,
            file_path=file_path,
            doc_id=doc_id,
            metadata=metadata,
            allowed_fields=allowed_fields,
        )

        if extracted_meta:
            await self._sync_metadata_to_db(kb, doc_id, extracted_meta)

    @staticmethod
    def _get_pdf_page_count(file_path: str) -> int:
        """Get the total number of pages in a PDF."""
        try:
            import fitz
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires PyMuPDF. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )
        doc = fitz.open(file_path)
        count = len(doc)
        doc.close()
        return count

    @staticmethod
    def _detect_image_pages_embedded(file_path: str) -> set[int]:
        """Detect PDF pages containing embedded raster images using pdfplumber.

        Returns a set of zero-based page indices that contain images.
        """
        try:
            import pdfplumber
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires pdfplumber for image detection. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )

        image_pages: set[int] = set()
        with pdfplumber.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                if page.images:
                    image_pages.add(page_idx)

        return image_pages

    @staticmethod
    def _detect_image_pages_render(file_path: str) -> set[int]:
        """Detect PDF pages containing images or complex drawings using PyMuPDF.

        Uses get_images() for raster images and get_drawings() for vector
        graphics (charts, diagrams). A page is flagged if it has any embedded
        images OR more than _RENDER_DRAWING_THRESHOLD vector drawing operations.
        """
        try:
            import fitz
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires PyMuPDF for render-mode detection. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )

        image_pages: set[int] = set()
        doc = fitz.open(file_path)
        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                # Check for embedded raster images
                if page.get_images(full=False):
                    image_pages.add(page_idx)
                    continue
                # Check for complex vector drawings (charts, diagrams)
                drawings = page.get_drawings()
                if len(drawings) > _RENDER_DRAWING_THRESHOLD:
                    image_pages.add(page_idx)
        finally:
            doc.close()

        return image_pages

    @staticmethod
    def _auto_vlm_extract_text_pages(
        file_path: str, page_indices: set[int],
    ) -> list[dict]:
        """Extract text and tables from specific PDF pages using pdfplumber.

        Reuses the same extraction logic as SimpleParser: tables are extracted
        first, their bounding boxes are excluded from text extraction to avoid
        duplication, and tables are converted to markdown.
        """
        try:
            import pdfplumber
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires pdfplumber. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )
        from inforag.parser.simple_parser import SimpleParser

        content_list: list[dict] = []

        with pdfplumber.open(file_path) as pdf:
            for page_idx in sorted(page_indices):
                if page_idx >= len(pdf.pages):
                    continue
                page = pdf.pages[page_idx]

                # --- Tables ---
                tables = page.extract_tables() or []
                table_bboxes = []
                if tables:
                    for tbl_obj in page.find_tables():
                        table_bboxes.append(tbl_obj.bbox)

                    for table in tables:
                        md = SimpleParser._table_to_markdown(table)
                        if md:
                            content_list.append({
                                "type": "table",
                                "table_body": md,
                                "table_caption": [],
                                "table_footnote": [],
                                "img_path": "",
                                "page_idx": page_idx,
                            })

                # --- Text (excluding table regions) ---
                if table_bboxes:
                    filtered_page = page
                    for bbox in table_bboxes:
                        filtered_page = filtered_page.filter(
                            lambda obj, b=bbox: not (
                                obj.get("x0", 0) >= b[0] - 1
                                and obj.get("top", 0) >= b[1] - 1
                                and obj.get("x1", 0) <= b[2] + 1
                                and obj.get("bottom", 0) <= b[3] + 1
                            )
                        )
                    text = filtered_page.extract_text()
                else:
                    text = page.extract_text()

                if text and text.strip():
                    content_list.append({
                        "type": "text",
                        "text": text.strip(),
                        "page_idx": page_idx,
                    })

        return content_list

    @staticmethod
    def _auto_vlm_render_pages(
        file_path: str, page_indices: list[int], output_dir: str,
    ) -> list[str]:
        """Render specific PDF pages to PNG images using PyMuPDF.

        Returns list of image file paths in the same order as page_indices.
        """
        try:
            import fitz
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires PyMuPDF. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )

        stem = Path(file_path).stem
        vlm_dir = Path(output_dir) / "vlm_pages"
        vlm_dir.mkdir(parents=True, exist_ok=True)

        doc = fitz.open(file_path)
        image_paths: list[str] = []
        try:
            zoom = 400.0 / 72.0
            mat = fitz.Matrix(zoom, zoom)
            for page_idx in page_indices:
                if page_idx >= len(doc):
                    continue
                page = doc[page_idx]
                pix = page.get_pixmap(matrix=mat)
                img_path = vlm_dir / f"{stem}_page_{page_idx}.png"
                pix.save(str(img_path))
                image_paths.append(str(img_path))
        finally:
            doc.close()

        logger.info(
            "auto-vlm: rendered %d pages from %s",
            len(image_paths), Path(file_path).name,
        )
        return image_paths
