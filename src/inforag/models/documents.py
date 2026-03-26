"""Document request/response models."""

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed",
    FETCHED = "fetched"


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading a document."""

    id: str = Field(..., description="Unique document identifier.")
    filename: str = Field(..., description="Original uploaded filename.")
    content_type: Optional[str] = Field(default=None, description="MIME type of the uploaded file.")
    size_bytes: int = Field(..., description="File size in bytes.")
    status: DocumentStatus = Field(default=DocumentStatus.UPLOADED, description="Current processing status.")
    parser: Optional[str] = Field(default=None, description="Parser assigned to this document.")
    created_at: datetime = Field(..., description="Upload timestamp (UTC).")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary key-value metadata.")



class DocumentResponse(BaseModel):
    """Full document details including processing results."""

    id: str = Field(..., description="Unique document identifier.")
    filename: str = Field(..., description="Original uploaded filename.")
    content_type: Optional[str] = Field(default=None, description="MIME type of the uploaded file.")
    size_bytes: int = Field(default=0, description="File size in bytes.")
    status: DocumentStatus = Field(..., description="Current processing status.")
    parser: Optional[str] = Field(default=None, description="Parser used for this document.")
    created_at: Optional[datetime] = Field(default=None, description="Upload timestamp (UTC).")
    updated_at: Optional[datetime] = Field(default=None, description="Last status change timestamp (UTC).")
    content_length: Optional[int] = Field(default=None, description="Character count of extracted text content.")
    chunks_count: Optional[int] = Field(default=None, description="Number of text chunks after splitting.")
    word_count: Optional[int] = Field(default=None, description="Word count of extracted text content.")
    retrieval_count: int = Field(default=0, description="Number of times this document was used in queries.")
    enabled: bool = Field(default=True, description="Whether the document is enabled for retrieval.")
    chunking_mode: str = Field(default="general", description="Chunking strategy: general, semantic, qa, paragraph.")
    error_message: Optional[str] = Field(default=None, description="Error details if processing failed.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary key-value metadata.")


class DocumentProcessRequest(BaseModel):
    """Options for document processing."""

    parse_method: str = Field(default="auto", description="Parsing method hint: 'auto', 'paddle', or 'docling'.")
    enable_image_processing: bool = Field(default=True, description="Extract and process images from the document.")
    enable_table_processing: bool = Field(default=True, description="Extract and process tables from the document.")
    enable_equation_processing: bool = Field(default=True, description="Extract and process equations from the document.")


class DocumentProcessResponse(BaseModel):
    """Response returned when document processing is started."""

    id: str = Field(..., description="Document identifier.")
    status: DocumentStatus = Field(..., description="Processing status (always 'processing').")
    message: str = Field(..., description="Human-readable status message.")


class DocumentStatusResponse(BaseModel):
    """Detailed document processing status."""

    id: str = Field(..., description="Document identifier.")
    status: DocumentStatus = Field(..., description="Current processing status.")
    content_length: Optional[int] = Field(default=None, description="Character count of extracted text.")
    chunks_count: Optional[int] = Field(default=None, description="Number of text chunks created.")
    error_message: Optional[str] = Field(default=None, description="Error details if processing failed.")
    created_at: Optional[datetime] = Field(default=None, description="Upload timestamp (UTC).")
    updated_at: Optional[datetime] = Field(default=None, description="Last status change timestamp (UTC).")


class DocumentListResponse(BaseModel):
    """Paginated list of documents."""

    documents: list[DocumentResponse] = Field(description="Documents on the current page.")
    pagination: "Pagination" = Field(description="Pagination metadata.")
    status_counts: dict[str, int] = Field(default_factory=dict, description="Count of documents per status.")


class TextInsertRequest(BaseModel):
    """Request to insert raw text into the knowledge base."""

    text: str = Field(..., min_length=1, description="Raw text content to insert.")
    source: str = Field(default="manual_entry", description="Source label for provenance tracking.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary key-value metadata.")


class TextInsertResponse(BaseModel):
    """Response returned after inserting raw text."""

    id: str = Field(..., description="Generated document identifier for the text.")
    status: DocumentStatus = Field(..., description="Processing status (always 'processing').")
    content_length: int = Field(..., description="Character count of the inserted text.")
    source: str = Field(..., description="Source label provided in the request.")


class DocumentSortField(str, Enum):
    """Fields available for sorting document listings."""

    CREATED_AT = "created_at"
    UPDATED_AT = "updated_at"
    FILENAME = "filename"
    WORD_COUNT = "word_count"
    SIZE_BYTES = "size_bytes"
    RETRIEVAL_COUNT = "retrieval_count"
    STATUS = "status"


class DocumentUpdateRequest(BaseModel):
    """Request to update document metadata."""

    enabled: Optional[bool] = Field(None, description="Enable or disable this document for retrieval.")
    chunking_mode: Optional[str] = Field(None, description="Change chunking strategy.")


class BulkDocumentActionRequest(BaseModel):
    """Request for bulk document operations."""

    document_ids: list[str] = Field(..., min_length=1, max_length=100, description="List of document IDs to act on.")
    action: str = Field(..., description="Action to perform: 'enable', 'disable', or 'delete'.")


class BulkDocumentActionResponse(BaseModel):
    """Response for bulk document operations."""

    action: str = Field(..., description="Action that was performed.")
    affected_count: int = Field(..., description="Number of documents affected.")
    document_ids: list[str] = Field(..., description="IDs of affected documents.")


class KBStatsResponse(BaseModel):
    """Aggregate statistics for a knowledgebase."""

    total_documents: int = Field(default=0, description="Total number of documents.")
    total_words: int = Field(default=0, description="Sum of word_count across all documents.")
    status_counts: dict[str, int] = Field(default_factory=dict, description="Count per status.")
    enabled_count: int = Field(default=0, description="Number of enabled documents.")
    disabled_count: int = Field(default=0, description="Number of disabled documents.")


# Avoid circular import
from inforag.models.common import Pagination  # noqa: E402

DocumentListResponse.model_rebuild()
