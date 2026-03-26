"""Multi-knowledgebase query request/response models."""

from typing import Any, Optional

from pydantic import BaseModel, Field

from inforag.models.queries import QueryMode


class MultiKBQueryRequest(BaseModel):
    """Request to query across multiple knowledgebases."""

    query: str = Field(..., min_length=1, description="The natural-language question to ask.")
    kb_ids: list[str] = Field(..., min_length=1, description="List of knowledgebase IDs to query.")
    mode: QueryMode = Field(default=QueryMode.MIX, description="RAG retrieval mode for each KB query.")
    top_k: int = Field(default=60, ge=1, le=500, description="Maximum number of chunks to retrieve per KB.")
    merge_prompt: Optional[str] = Field(
        None,
        description="Custom system prompt for the LLM merge step. "
        "If not provided, a default merge prompt is used.",
    )


class KBQueryResult(BaseModel):
    """Individual query result from a single knowledgebase."""

    kb_id: str = Field(..., description="Knowledgebase identifier.")
    kb_name: str = Field(..., description="Knowledgebase name.")
    response: str = Field(..., description="Answer from this knowledgebase.")


class MultiKBQueryResponse(BaseModel):
    """Merged response from querying multiple knowledgebases."""

    response: str = Field(..., description="Unified answer synthesized from all KB results.")
    kb_results: list[KBQueryResult] = Field(description="Individual per-KB answers before merging.")
    mode: str = Field(..., description="RAG retrieval mode that was used.")
    knowledgebases_queried: int = Field(..., description="Number of knowledgebases that were queried.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional response metadata.")
