"""Metadata field and document metadata request/response models."""

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Enums ───────────────────────────────────────────────────────

class MetadataFieldType(str, Enum):
    STRING = "string"
    NUMBER = "number"
    DATE = "date"


class MetadataFilterOperator(str, Enum):
    EQ = "eq"
    NE = "ne"
    GT = "gt"
    LT = "lt"
    GTE = "gte"
    LTE = "lte"
    CONTAINS = "contains"


# ── Field CRUD Models ──────────────────────────────────────────

class MetadataFieldCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255, description="Field name (unique per KB).")
    field_type: MetadataFieldType = Field(..., description="Data type: string, number, or date.")


class MetadataFieldUpdateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255, description="New field name.")


class MetadataFieldResponse(BaseModel):
    id: str
    name: str
    field_type: MetadataFieldType
    created_at: datetime


# ── Document Metadata Value Models ─────────────────────────────

class MetadataValueItem(BaseModel):
    """A single field_id + value pair for setting metadata."""
    field_id: str = Field(..., description="ID of the metadata field.")
    value: Any = Field(..., description="Value to assign (type must match field_type).")


class DocumentMetadataSetRequest(BaseModel):
    """Set metadata values on a single document."""
    metadata: list[MetadataValueItem] = Field(
        ..., min_length=1, max_length=50, description="Metadata key-value pairs."
    )


class DocumentMetadataValueResponse(BaseModel):
    """A single metadata value with field info."""
    field_id: str
    field_name: str
    field_type: MetadataFieldType
    value: Any


class DocumentMetadataResponse(BaseModel):
    """All metadata values for a document."""
    doc_id: str
    metadata: list[DocumentMetadataValueResponse]


# ── Batch Metadata Models ──────────────────────────────────────

class BatchMetadataRequest(BaseModel):
    """Set metadata across multiple documents."""
    document_ids: list[str] = Field(..., min_length=1, max_length=100)
    metadata: list[MetadataValueItem] = Field(..., min_length=1, max_length=50)


class BatchMetadataResponse(BaseModel):
    affected_documents: int
    fields_set: int


# ── Metadata Filter Models (for query pre-filtering) ──────────

class MetadataFilter(BaseModel):
    """A single filter condition on a metadata field."""
    field_id: str = Field(..., description="Metadata field ID to filter on.")
    operator: MetadataFilterOperator = Field(
        default=MetadataFilterOperator.EQ, description="Comparison operator."
    )
    value: Any = Field(..., description="Value to compare against.")
