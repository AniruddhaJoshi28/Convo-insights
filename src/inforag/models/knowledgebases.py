"""Knowledgebase request/response models."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field



class KnowledgebaseStatus(str, Enum):
    ACTIVE = "active"
    INITIALIZING = "initializing"
    ERROR = "error"


class KnowledgebaseCreateRequest(BaseModel):
    """Request to create a new knowledgebase."""

    name: str = Field(..., min_length=1, max_length=255, description="Unique name for the knowledgebase.")
    description: str = Field(default="", max_length=2000, description="Optional description of the knowledgebase's purpose.")
    graph_enabled: bool = Field(default=True, description="Enable knowledge graph extraction during document processing. Disabling saves LLM tokens and time.")
    storage_type: str= Field(description= "Storage Type for this KB")
    # Per-KB model overrides (omit or set to null to use global env defaults)
    llm_model: Optional[str] = Field(default=None, description="LLM model name override (e.g. 'gpt-4o', 'claude-sonnet-4-20250514'). Null = use global default.")
    llm_api_base: Optional[str] = Field(default=None, description="LLM API base URL override. Null = use global default.")
    llm_api_key: Optional[str] = Field(default=None, description="LLM API key override. Null = use global default.")
    embedding_model: Optional[str] = Field(default=None, description="Embedding model name override (e.g. 'text-embedding-3-large'). Null = use global default.")
    embedding_api_base: Optional[str] = Field(default=None, description="Embedding API base URL override. Null = use global default.")
    embedding_api_key: Optional[str] = Field(default=None, description="Embedding API key override. Null = use global default.")
    embedding_dimensions: Optional[int] = Field(default=None, ge=1, description="Embedding dimensions override. Null = use global default.")
    embedding_max_tokens: Optional[int] = Field(default=None, ge=1, description="Embedding max token size override. Null = use global default.")


class KnowledgebaseUpdateRequest(BaseModel):
    """Request to update knowledgebase metadata."""

    name: Optional[str] = Field(None, min_length=1, max_length=255, description="New name (must be unique across all KBs).")
    description: Optional[str] = Field(None, max_length=2000, description="New description text.")

    # Per-KB model overrides (omit to leave unchanged, set to null to clear override)
    llm_model: Optional[str] = Field(default=None, description="LLM model name override. Null = clear override (use global default).")
    llm_api_base: Optional[str] = Field(default=None, description="LLM API base URL override.")
    llm_api_key: Optional[str] = Field(default=None, description="LLM API key override.")
    embedding_model: Optional[str] = Field(default=None, description="Embedding model name override.")
    embedding_api_base: Optional[str] = Field(default=None, description="Embedding API base URL override.")
    embedding_api_key: Optional[str] = Field(default=None, description="Embedding API key override.")
    embedding_dimensions: Optional[int] = Field(default=None, ge=1, description="Embedding dimensions override.")
    embedding_max_tokens: Optional[int] = Field(default=None, ge=1, description="Embedding max token size override.")


class KnowledgebaseResponse(BaseModel):
    """Knowledgebase details."""

    id: str = Field(..., description="Unique knowledgebase identifier (e.g. 'kb-a1b2c3d4e5f6').")
    name: str = Field(..., description="Knowledgebase name.")
    description: str = Field(default="", description="Knowledgebase description.")
    status: KnowledgebaseStatus = Field(default=KnowledgebaseStatus.ACTIVE, description="Current KB status.")
    graph_enabled: bool = Field(default=True, description="Whether knowledge graph extraction is enabled.")
    document_count: int = Field(default=0, description="Number of documents in the knowledgebase.")
    llm_model: Optional[str] = Field(default=None, description="KB-specific LLM model override (null = using global default).")
    llm_api_base: Optional[str] = Field(default=None, description="KB-specific LLM API base URL override.")
    embedding_model: Optional[str] = Field(default=None, description="KB-specific embedding model override (null = using global default).")
    embedding_api_base: Optional[str] = Field(default=None, description="KB-specific embedding API base URL override.")
    embedding_dimensions: Optional[int] = Field(default=None, description="KB-specific embedding dimensions override.")
    embedding_max_tokens: Optional[int] = Field(default=None, description="KB-specific embedding max token size override.")
    created_at: datetime = Field(..., description="Creation timestamp (UTC).")
    updated_at: datetime = Field(..., description="Last update timestamp (UTC).")


class KnowledgebaseListResponse(BaseModel):
    """Paginated list of knowledgebases."""

    knowledgebases: list[KnowledgebaseResponse] = Field(description="Knowledgebases on the current page.")
    pagination: "Pagination" = Field(description="Pagination metadata.")


# Avoid circular import
from inforag.models.common import Pagination  # noqa: E402

KnowledgebaseListResponse.model_rebuild()

class S3ConfigRequest(BaseModel):
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_region_name: str
    aws_bucket_name: str
    aws_session_token: str | None = None
    prefix: str = ""


