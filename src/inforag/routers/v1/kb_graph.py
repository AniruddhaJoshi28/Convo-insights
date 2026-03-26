"""KB-scoped knowledge graph read endpoints."""

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse

from inforag.dependencies import get_kb_manager, verify_api_key
from inforag.models.graph import (
    EntityExistsResponse,
    GraphDataResponse,
    GraphNode,
    GraphStatsResponse,
    LabelResponse,
    PopularLabelItem,
    PopularLabelsResponse,
)
from inforag.models.responses import error_responses
from inforag.services.kb_manager import KnowledgebaseManager

router = APIRouter()


@router.get(
    "/{kb_id}/graph/stats",
    summary="Get KB graph statistics",
    response_model=GraphStatsResponse,
    responses=error_responses(401, 404, 500, 503),
)
async def kb_graph_stats(
    kb_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Graph statistics for a knowledgebase: node count, edge count, entity type distribution."""
    kb = mgr.get_kb(kb_id)
    stats = await mgr.get_graph_stats(kb)
    return GraphStatsResponse(**stats)


@router.get(
    "/{kb_id}/graph",
    summary="Get KB full graph data",
    response_model=GraphDataResponse,
    responses=error_responses(401, 404, 500, 503),
)
async def kb_graph_data(
    kb_id: str,
    max_nodes: int = Query(1000, ge=1, le=10000, description="Maximum number of nodes to return."),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Full graph data for a KB with configurable node limit."""
    kb = mgr.get_kb(kb_id)
    data = await mgr.get_graph_data(kb, max_nodes=max_nodes)
    return GraphDataResponse(
        nodes=[GraphNode(**n) for n in data["nodes"]],
        edges=data["edges"],
        stats=GraphStatsResponse(**data["stats"]),
    )


@router.get(
    "/{kb_id}/graph/labels",
    summary="List KB entity labels",
    response_model=LabelResponse,
    responses=error_responses(401, 404, 500, 503),
)
async def kb_graph_labels(
    kb_id: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """List all entity labels/types in the KB's graph."""
    kb = mgr.get_kb(kb_id)
    labels = await mgr.get_graph_labels(kb)
    return LabelResponse(labels=labels)


@router.get(
    "/{kb_id}/graph/labels/popular",
    summary="List popular KB entity labels",
    response_model=PopularLabelsResponse,
    responses=error_responses(401, 404, 500, 503),
)
async def kb_popular_labels(
    kb_id: str,
    limit: int = Query(20, ge=1, le=100, description="Maximum number of labels to return."),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Labels sorted by node count (most common first) within a KB."""
    kb = mgr.get_kb(kb_id)
    popular = await mgr.get_popular_labels(kb, limit=limit)
    return PopularLabelsResponse(
        labels=[PopularLabelItem(label=p["label"], count=p["count"]) for p in popular]
    )


@router.get(
    "/{kb_id}/graph/subgraph",
    summary="Get KB subgraph around entity",
    response_model=GraphDataResponse,
    responses=error_responses(401, 404, 500, 503),
)
async def kb_subgraph(
    kb_id: str,
    entity_name: str = Query(..., description="Entity name to center the subgraph around."),
    max_depth: int = Query(3, ge=1, le=10, description="Maximum traversal depth."),
    max_nodes: int = Query(1000, ge=1, le=10000, description="Maximum number of nodes."),
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Get a connected subgraph around an entity within a KB."""
    kb = mgr.get_kb(kb_id)
    entity_data = await mgr.get_entity(kb, entity_name)
    if not entity_data:
        return {"nodes": [], "edges": [], "stats": {"node_count": 0, "edge_count": 0}}

    nodes = [entity_data["entity"]] + entity_data["neighbors"][:max_nodes - 1]
    return {
        "nodes": nodes,
        "edges": entity_data["edges"],
        "stats": {"node_count": len(nodes), "edge_count": len(entity_data["edges"])},
    }


@router.get(
    "/{kb_id}/graph/entities/{entity_name}",
    summary="Get KB entity details",
    responses=error_responses(401, 404, 500, 503),
)
async def kb_entity_detail(
    kb_id: str,
    entity_name: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Get entity details and all connected neighbors/edges within a KB."""
    kb = mgr.get_kb(kb_id)
    data = await mgr.get_entity(kb, entity_name)
    if not data:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "ENTITY_NOT_FOUND", "message": f"Entity '{entity_name}' not found"}},
        )
    return data


@router.get(
    "/{kb_id}/graph/entities/{entity_name}/exists",
    summary="Check KB entity existence",
    response_model=EntityExistsResponse,
    responses=error_responses(401, 404, 500, 503),
)
async def kb_entity_exists(
    kb_id: str,
    entity_name: str,
    mgr: KnowledgebaseManager = Depends(get_kb_manager),
    _auth: str = Depends(verify_api_key),
):
    """Check if an entity exists in a KB's knowledge graph."""
    kb = mgr.get_kb(kb_id)
    exists = await mgr.entity_exists(kb, entity_name)
    return EntityExistsResponse(entity_name=entity_name, exists=exists)
