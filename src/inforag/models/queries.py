"""Query request/response models."""

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from inforag.models.metadata import MetadataFilter


class QueryMode(str, Enum):
    LOCAL = "local"
    GLOBAL = "global"
    HYBRID = "hybrid"
    NAIVE = "naive"
    MIX = "mix"
    BYPASS = "bypass"


class ConversationMessage(BaseModel):
    """A single message in the conversation history."""

    role: str = Field(..., pattern="^(user|assistant|system)$", description="Message role: 'user', 'assistant', or 'system'.")
    content: str = Field(..., description="Message text content.")


class QueryRequest(BaseModel):
    """Standard RAG query request."""

    query: str = Field(..., min_length=1, description="The natural-language question to ask.")
    mode: QueryMode = Field(default=QueryMode.MIX, description="RAG retrieval mode: local, global, hybrid, naive, mix, or bypass.")
    top_k: int = Field(default=60, ge=1, le=500, description="Maximum number of chunks to retrieve.")
    include_references: bool = Field(default=True, description="Whether to include source references in the response.")
    conversation_history: list[ConversationMessage] = Field(default_factory=list, description="Prior conversation turns for multi-turn context.")
    system_prompt: Optional[str] = Field(default=None, description="Custom system prompt to override the default.")
    response_type: str = Field(default="Multiple Paragraphs", description="Desired response format hint for the LLM.")
    metadata_filters: list[MetadataFilter] = Field(default_factory=list, description="Optional metadata filters. Only documents matching ALL filters are included.")


class Reference(BaseModel):
    """A source reference for a query response."""

    reference_id: str = Field(..., description="Identifier of the source chunk or document.")
    file_path: Optional[str] = Field(default=None, description="Original file path of the source document.")


class QueryResponse(BaseModel):
    """Standard RAG query response."""

    response: str = Field(..., description="The generated answer text.")
    references: list[Reference] = Field(default_factory=list, description="Source references used to generate the answer.")
    mode: str = Field(..., description="RAG retrieval mode that was used.")
    knowledgebase_id: Optional[str] = Field(default=None, description="ID of the knowledgebase that was queried.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional response metadata.")


class MultimodalContentItem(BaseModel):
    """A single multimodal content item (image, table, or equation)."""

    type: str = Field(..., pattern="^(image|table|equation)$", description="Content type: 'image', 'table', or 'equation'.")
    img_path: Optional[str] = Field(default=None, description="File path to the image (for type 'image').")
    table_data: Optional[str] = Field(default=None, description="Table data as text or markdown (for type 'table').")
    latex: Optional[str] = Field(default=None, description="LaTeX equation string (for type 'equation').")
    text: Optional[str] = Field(default=None, description="Fallback text description of the content.")


class MultimodalQueryRequest(BaseModel):
    """Query with multimodal content (images, tables, equations)."""

    query: str = Field(..., min_length=1, description="The natural-language question to ask.")
    multimodal_content: list[MultimodalContentItem] = Field(default_factory=list, description="Multimodal content items to include in the query context.")
    mode: QueryMode = Field(default=QueryMode.MIX, description="RAG retrieval mode.")
    top_k: int = Field(default=60, ge=1, le=500, description="Maximum number of chunks to retrieve.")
    system_prompt: Optional[str] = Field(default=None, description="Custom system prompt override.")
    metadata_filters: list[MetadataFilter] = Field(default_factory=list, description="Optional metadata filters. Only documents matching ALL filters are included.")


class VLMQueryRequest(BaseModel):
    """Vision-language model enhanced query."""

    query: str = Field(..., min_length=1, description="The natural-language question to ask.")
    mode: QueryMode = Field(default=QueryMode.MIX, description="RAG retrieval mode.")
    system_prompt: Optional[str] = Field(default=None, description="Custom system prompt override.")


class VLMQueryResponse(BaseModel):
    """Response from a VLM-enhanced query."""

    response: str = Field(..., description="The generated answer text.")
    vlm_enhanced: bool = Field(default=False, description="Whether VLM image analysis was used.")
    images_analyzed: int = Field(default=0, description="Number of images analyzed by the VLM.")
    mode: str = Field(..., description="RAG retrieval mode that was used.")
    knowledgebase_id: Optional[str] = Field(default=None, description="ID of the knowledgebase that was queried.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional response metadata.")


class ContextQueryRequest(BaseModel):
    """Context-only query (retrieval without LLM generation)."""

    query: str = Field(..., min_length=1, description="The natural-language query for context retrieval.")
    mode: QueryMode = Field(default=QueryMode.MIX, description="RAG retrieval mode.")
    top_k: int = Field(default=60, ge=1, le=500, description="Maximum number of chunks to retrieve.")
    metadata_filters: list[MetadataFilter] = Field(default_factory=list, description="Optional metadata filters. Only documents matching ALL filters are included.")


class ContextQueryResponse(BaseModel):
    """Response containing raw retrieval context (no LLM generation)."""

    context: str = Field(..., description="Retrieved context text from the knowledge graph and vector store.")
    mode: str = Field(..., description="RAG retrieval mode that was used.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional response metadata.")


class StreamChunk(BaseModel):
    """Schema for a single line in the NDJSON stream (documentation only)."""

    chunk: str = Field(..., description="A text chunk of the streamed answer.")
