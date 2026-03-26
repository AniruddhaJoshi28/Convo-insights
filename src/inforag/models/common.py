"""Shared Pydantic models: pagination, error envelope, etc."""

from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class Pagination(BaseModel):
    page: int = Field(default=1, description="Current page number (1-indexed).")
    page_size: int = Field(default=20, description="Number of items per page.")
    total_count: int = Field(default=0, description="Total number of items across all pages.")
    total_pages: int = Field(default=0, description="Total number of pages.")
    has_next: bool = Field(default=False, description="Whether a next page exists.")
    has_prev: bool = Field(default=False, description="Whether a previous page exists.")


class PaginatedResponse(BaseModel, Generic[T]):
    data: list[T] = Field(description="List of items on the current page.")
    pagination: Pagination = Field(description="Pagination metadata.")


class ErrorDetail(BaseModel):
    code: str = Field(..., description="Machine-readable error code (e.g. DOCUMENT_NOT_FOUND).")
    message: str = Field(..., description="Human-readable error description.")
    request_id: Optional[str] = Field(default=None, description="Correlation ID for request tracing.")
    details: Optional[Any] = Field(default=None, description="Additional error context, if any.")


class ErrorResponse(BaseModel):
    error: ErrorDetail = Field(..., description="Error details.")


class StatusResponse(BaseModel):
    status: str = Field(..., description="Operation result status (e.g. 'ok', 'deleted').")
    message: str = Field(..., description="Human-readable result message.")


class DeleteResponse(BaseModel):
    """Response returned when a resource is deleted."""

    status: str = Field(..., description="Always 'deleted'.")
    id: str = Field(..., description="ID of the deleted resource.")


class PaginationParams(BaseModel):
    page: int = Field(default=1, ge=1, description="Page number to retrieve (1-indexed).")
    page_size: int = Field(default=20, ge=1, le=100, description="Number of items per page (1-100).")
