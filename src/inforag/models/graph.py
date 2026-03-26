"""Knowledge graph request/response models."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class GraphNode(BaseModel):
    """A node (entity) in the knowledge graph."""

    id: str = Field(..., description="Unique node identifier (entity name).")
    entity_type: Optional[str] = Field(default=None, description="Entity type/label (e.g. 'PERSON', 'ORGANIZATION').")
    description: Optional[str] = Field(default=None, description="Textual description of the entity.")
    source_id: Optional[str] = Field(default=None, description="Source document ID that introduced this entity.")


class GraphEdge(BaseModel):
    """An edge (relationship) in the knowledge graph."""

    source: str = Field(..., description="Source node ID.")
    target: str = Field(..., description="Target node ID.")
    keywords: Optional[str] = Field(default=None, description="Relationship keywords or label.")
    weight: float = Field(default=1.0, description="Edge weight/strength.")
    description: Optional[str] = Field(default=None, description="Textual description of the relationship.")
    source_id: Optional[str] = Field(default=None, description="Source document ID that introduced this relationship.")


class GraphStatsResponse(BaseModel):
    """Knowledge graph statistics."""

    node_count: int = Field(default=0, description="Total number of nodes in the graph.")
    edge_count: int = Field(default=0, description="Total number of edges in the graph.")
    entity_types: dict[str, int] = Field(default_factory=dict, description="Node count per entity type label.")


class GraphDataResponse(BaseModel):
    """Full graph data with nodes and edges."""

    nodes: list[GraphNode] = Field(default_factory=list, description="List of graph nodes.")
    edges: list[GraphEdge] = Field(default_factory=list, description="List of graph edges.")
    stats: GraphStatsResponse = Field(description="Graph statistics summary.")


class LabelResponse(BaseModel):
    """List of entity type labels in the graph."""

    labels: list[str] = Field(default_factory=list, description="Distinct entity type labels.")


class PopularLabelItem(BaseModel):
    """An entity label with its node count."""

    label: str = Field(..., description="Entity type label.")
    count: int = Field(..., description="Number of nodes with this label.")


class PopularLabelsResponse(BaseModel):
    """Entity labels sorted by popularity."""

    labels: list[PopularLabelItem] = Field(default_factory=list, description="Labels sorted by node count (descending).")


class EntityDetailResponse(BaseModel):
    """Full entity details including neighbors and edges."""

    entity: GraphNode = Field(..., description="The requested entity node.")
    neighbors: list[GraphNode] = Field(default_factory=list, description="Directly connected neighbor nodes.")
    edges: list[GraphEdge] = Field(default_factory=list, description="Edges connecting this entity to its neighbors.")


class EntityExistsResponse(BaseModel):
    """Response for entity existence check."""

    entity_name: str = Field(..., description="Entity name that was checked.")
    exists: bool = Field(..., description="Whether the entity exists in the knowledge graph.")


class SubgraphRequest(BaseModel):
    """Parameters for subgraph extraction."""

    label: str = Field(..., description="Entity name or label to center the subgraph around.")
    max_depth: int = Field(default=3, ge=1, le=10, description="Maximum traversal depth from the center node.")
    max_nodes: int = Field(default=1000, ge=1, le=10000, description="Maximum number of nodes to return.")
