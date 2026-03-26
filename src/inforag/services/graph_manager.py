"""Knowledge graph operations for knowledgebases."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from inforag.services.kb_manager import KBInstance, KnowledgebaseManager

logger = logging.getLogger(__name__)


class GraphManager:
    """Manages knowledge graph operations for knowledgebases."""

    def __init__(self, mgr: KnowledgebaseManager) -> None:
        self._mgr = mgr

    async def get_graph_stats(self, kb: KBInstance) -> dict[str, Any]:
        """Get knowledge graph statistics for a KB (cached for 60s)."""
        if not kb.graph_enabled:
            return {"node_count": 0, "edge_count": 0, "entity_types": {}}

        if kb._graph_stats_cache is not None:
            age = time.monotonic() - kb._graph_stats_cache_time
            if age < 60:
                return kb._graph_stats_cache

        await self._mgr._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph

        # get_all_nodes() returns list[dict] with 'id', 'entity_type', etc.
        nodes = await kg.get_all_nodes()
        edges = await kg.get_all_edges()

        entity_types: dict[str, int] = {}
        for node in nodes:
            et = node.get("entity_type", "unknown")
            entity_types[et] = entity_types.get(et, 0) + 1

        stats = {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "entity_types": entity_types,
        }
        kb._graph_stats_cache = stats
        kb._graph_stats_cache_time = time.monotonic()
        return stats

    async def get_graph_data(self, kb: KBInstance, max_nodes: int = 1000) -> dict[str, Any]:
        """Get graph nodes and edges for a KB."""
        if not kb.graph_enabled:
            return {"nodes": [], "edges": [], "stats": {"node_count": 0, "edge_count": 0}}

        await self._mgr._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph

        # get_all_nodes() returns list[dict] with 'id', 'entity_type', etc.
        all_nodes = await kg.get_all_nodes()
        node_list = [
            {
                "id": n.get("id"),
                "entity_type": n.get("entity_type"),
                "description": n.get("description"),
                "source_id": n.get("source_id"),
            }
            for n in all_nodes[:max_nodes]
        ]

        # get_all_edges() returns list[dict] with 'source', 'target', etc.
        all_edges = await kg.get_all_edges()
        edge_list = []
        node_ids = {n["id"] for n in node_list}
        for edge in all_edges:
            src, tgt = edge.get("source"), edge.get("target")
            if src in node_ids and tgt in node_ids:
                edge_list.append({
                    "source": src,
                    "target": tgt,
                    "keywords": edge.get("keywords"),
                    "weight": edge.get("weight", 1.0),
                    "description": edge.get("description"),
                })

        return {
            "nodes": node_list,
            "edges": edge_list,
            "stats": {"node_count": len(all_nodes), "edge_count": len(all_edges)},
        }

    async def get_entity(self, kb: KBInstance, entity_name: str) -> Optional[dict[str, Any]]:
        """Get a single entity and its connections from a KB's graph.

        Uses get_node_edges() for O(degree) lookup instead of scanning all edges.
        """
        if not kb.graph_enabled:
            return None

        await self._mgr._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph
        node_data = await kg.get_node(entity_name)
        if not node_data:
            return None

        # get_node_edges() returns edges for this specific node — O(degree) vs O(E)
        node_edges = await kg.get_node_edges(entity_name)
        neighbors = []
        edges = []
        for edge in node_edges:
            src, tgt = edge.get("source"), edge.get("target")
            edges.append({
                "source": src,
                "target": tgt,
                "keywords": edge.get("keywords"),
                "weight": edge.get("weight", 1.0),
            })
            neighbor_id = tgt if src == entity_name else src
            neighbor_data = await kg.get_node(neighbor_id)
            if neighbor_data:
                neighbors.append({
                    "id": neighbor_id,
                    "entity_type": neighbor_data.get("entity_type"),
                    "description": neighbor_data.get("description"),
                })

        return {
            "entity": {
                "id": entity_name,
                "entity_type": node_data.get("entity_type"),
                "description": node_data.get("description"),
                "source_id": node_data.get("source_id"),
            },
            "neighbors": neighbors,
            "edges": edges,
        }

    async def entity_exists(self, kb: KBInstance, entity_name: str) -> bool:
        """Check if an entity exists in a KB's graph."""
        if not kb.graph_enabled:
            return False

        await self._mgr._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph
        return await kg.has_node(entity_name)

    async def get_graph_labels(self, kb: KBInstance) -> list[str]:
        """Get all entity labels/types using native storage method."""
        if not kb.graph_enabled:
            return []

        await self._mgr._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph
        if hasattr(kg, "get_all_labels"):
            return await kg.get_all_labels()
        # Fallback: compute from stats
        stats = await self.get_graph_stats(kb)
        return list(stats.get("entity_types", {}).keys())

    async def get_popular_labels(self, kb: KBInstance, limit: int = 20) -> list[dict[str, Any]]:
        """Get popular entity labels using native storage method."""
        if not kb.graph_enabled:
            return []

        await self._mgr._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph
        if hasattr(kg, "get_popular_labels"):
            result = await kg.get_popular_labels(limit=limit)
            # Normalize: some backends return list[str] instead of list[dict]
            if result and isinstance(result[0], str):
                return [{"label": lbl, "count": 0} for lbl in result]
            return result
        # Fallback: compute from cached stats
        stats = await self.get_graph_stats(kb)
        entity_types = stats.get("entity_types", {})
        sorted_types = sorted(entity_types.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [{"label": k, "count": v} for k, v in sorted_types]
