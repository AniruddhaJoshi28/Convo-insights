"""No-op graph storage for KBs with graph extraction disabled.

Implements LightRAG's BaseGraphStorage interface — all writes are no-ops,
all reads return empty results.  Used as a post-init swap when a KB has
``graph_enabled=False``, so that any graph operations (queries, stats, etc.)
gracefully return empty data instead of crashing.
"""

from dataclasses import dataclass

from lightrag.base import BaseGraphStorage
from lightrag.types import KnowledgeGraph


@dataclass
class NullGraphStorage(BaseGraphStorage):
    """Graph storage that stores nothing and returns empty results."""

    # --- Lifecycle ---

    async def initialize(self) -> None:
        pass

    async def finalize(self) -> None:
        pass

    async def index_done_callback(self) -> None:
        pass

    async def drop(self) -> dict[str, str]:
        return {"status": "success", "message": "data dropped"}

    # --- Read operations (all return empty/false/zero) ---

    async def has_node(self, node_id: str) -> bool:
        return False

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        return False

    async def node_degree(self, node_id: str) -> int:
        return 0

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        return 0

    async def get_node(self, node_id: str) -> dict[str, str] | None:
        return None

    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> dict[str, str] | None:
        return None

    async def get_node_edges(
        self, source_node_id: str
    ) -> list[tuple[str, str]] | None:
        return []

    async def get_all_labels(self) -> list[str]:
        return []

    async def get_all_nodes(self) -> list[dict]:
        return []

    async def get_all_edges(self) -> list[dict]:
        return []

    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        return []

    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        return []

    async def get_knowledge_graph(
        self, node_label: str, max_depth: int = 3, max_nodes: int = 1000
    ) -> KnowledgeGraph:
        return KnowledgeGraph()

    # --- Write operations (all no-ops) ---

    async def upsert_node(self, node_id: str, node_data: dict[str, str]) -> None:
        pass

    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> None:
        pass

    async def delete_node(self, node_id: str) -> None:
        pass

    async def remove_nodes(self, nodes: list[str]) -> None:
        pass

    async def remove_edges(self, edges: list[tuple[str, str]]) -> None:
        pass

    # --- Batch operations (override for efficiency — skip per-item calls) ---

    async def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]:
        return {}

    async def node_degrees_batch(self, node_ids: list[str]) -> dict[str, int]:
        return {}

    async def edge_degrees_batch(
        self, edge_pairs: list[tuple[str, str]]
    ) -> dict[tuple[str, str], int]:
        return {}

    async def get_edges_batch(
        self, pairs: list[dict[str, str]]
    ) -> dict[tuple[str, str], dict]:
        return {}

    async def get_nodes_edges_batch(
        self, node_ids: list[str]
    ) -> dict[str, list[tuple[str, str]]]:
        return {}
