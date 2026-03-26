"""Batch upload/processing request and response models."""

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class BatchStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    COMPLETED = "completed"
    PARTIAL_FAILURE = "partial_failure"
    FAILED = "failed"


class BatchDocumentInfo(BaseModel):
    """Status of a single document within a batch."""

    doc_id: str = Field(..., description="Document identifier.")
    filename: str = Field(..., description="Original uploaded filename.")
    status: str = Field(..., description="Current status: uploaded, processing, completed, or failed.")
    size_bytes: int = Field(default=0, description="File size in bytes.")
    error_message: Optional[str] = Field(default=None, description="Error details if processing failed.")


class BatchUploadFailure(BaseModel):
    """Details about a file that failed during batch upload."""

    filename: str = Field(..., description="Filename that failed to upload.")
    error: str = Field(..., description="Reason for the upload failure.")


class BatchUploadResponse(BaseModel):
    """Response returned after a batch upload."""

    batch_id: str = Field(..., description="Unique batch identifier for tracking progress.")
    kb_id: str = Field(..., description="Knowledgebase the batch was uploaded to.")
    total_documents: int = Field(..., description="Number of documents successfully uploaded.")
    uploaded: list[BatchDocumentInfo] = Field(description="Details of each successfully uploaded document.")
    failed: list[BatchUploadFailure] = Field(default_factory=list, description="Files that failed to upload (e.g. unsupported type).")
    status: BatchStatus = Field(default=BatchStatus.UPLOADED, description="Batch status after upload.")
    created_at: datetime = Field(..., description="Batch creation timestamp (UTC).")


class BatchProgressResponse(BaseModel):
    """Batch processing status with per-document progress."""

    batch_id: str = Field(..., description="Batch identifier.")
    kb_id: str = Field(..., description="Knowledgebase the batch belongs to.")
    status: BatchStatus = Field(..., description="Overall batch status.")
    total: int = Field(..., description="Total number of documents in the batch.")
    uploaded: int = Field(default=0, description="Documents in 'uploaded' state (not yet processing).")
    processing: int = Field(default=0, description="Documents currently being processed.")
    completed: int = Field(default=0, description="Documents that finished processing successfully.")
    failed: int = Field(default=0, description="Documents that failed processing.")
    progress_percent: float = Field(default=0.0, description="Percentage of documents completed (0-100).")
    documents: list[BatchDocumentInfo] = Field(description="Per-document status details.")
    created_at: datetime = Field(..., description="Batch creation timestamp (UTC).")
    updated_at: Optional[datetime] = Field(default=None, description="Last status update timestamp (UTC).")


class BatchListItem(BaseModel):
    """Summary of a batch in a list response."""

    batch_id: str = Field(..., description="Batch identifier.")
    status: BatchStatus = Field(..., description="Overall batch status.")
    total: int = Field(..., description="Total number of documents in the batch.")
    completed: int = Field(default=0, description="Documents completed successfully.")
    failed: int = Field(default=0, description="Documents that failed.")
    progress_percent: float = Field(default=0.0, description="Percentage of documents completed (0-100).")
    created_at: datetime = Field(..., description="Batch creation timestamp (UTC).")


class BatchListResponse(BaseModel):
    """Paginated list of batches."""

    batches: list[BatchListItem] = Field(description="Batches on the current page.")
    pagination: "Pagination" = Field(description="Pagination metadata.")


class BatchProcessResponse(BaseModel):
    """Response returned when batch processing is started."""

    batch_id: str = Field(..., description="Batch identifier.")
    status: BatchStatus = Field(..., description="Batch status (always 'processing').")
    message: str = Field(..., description="Human-readable status message.")
    total_documents: int = Field(..., description="Number of documents being processed.")


# Avoid circular import
from inforag.models.common import Pagination  # noqa: E402

BatchListResponse.model_rebuild()
