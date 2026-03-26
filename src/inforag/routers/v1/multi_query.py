"""Multi-knowledgebase query endpoint."""

from fastapi import APIRouter, Depends

from inforag.dependencies import get_kb_manager, verify_api_key
from inforag.models.multi_query import (
    KBQueryResult,
    MultiKBQueryRequest,
    MultiKBQueryResponse,
)
from inforag.models.responses import error_responses
from inforag.services.kb_manager import KnowledgebaseManager

router = APIRouter()


@router.post(
    "/query",
    summary="Query multiple knowledgebases",
    response_model=MultiKBQueryResponse,
    responses=error_responses(401, 404, 422, 500, 503),
)
async def query_multi_kb(
    request: MultiKBQueryRequest,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Query across multiple knowledgebases with LLM-merged results.

    Fans out the query to each KB in parallel, collects individual answers,
    then uses an LLM call to synthesize a single unified response.
    """
    kwargs = {}
    if request.top_k is not None:
        kwargs["top_k"] = request.top_k

    result = await mgr.query_multi(
        kb_ids=request.kb_ids,
        query_text=request.query,
        mode=request.mode,
        merge_prompt=request.merge_prompt,
        **kwargs,
    )

    return MultiKBQueryResponse(
        response=result["response"],
        kb_results=[KBQueryResult(**r) for r in result["kb_results"]],
        mode=request.mode,
        knowledgebases_queried=result["knowledgebases_queried"],
    )
