"""Tests for NullGraphStorage and graph_enabled KB feature."""

import pytest
from unittest.mock import AsyncMock

from lightrag.types import KnowledgeGraph

from inforag.storage.null_graph import NullGraphStorage


# ---------------------------------------------------------------------------
# NullGraphStorage unit tests
# ---------------------------------------------------------------------------


@pytest.fixture
def null_graph():
    """Create a NullGraphStorage instance."""
    return NullGraphStorage(
        namespace="test_ns",
        workspace="/tmp/test",
        global_config={},
        embedding_func=AsyncMock(),
    )


class TestNullGraphStorageReads:
    """All read operations should return empty/false/zero."""

    @pytest.mark.asyncio
    async def test_has_node(self, null_graph):
        assert await null_graph.has_node("any_node") is False

    @pytest.mark.asyncio
    async def test_has_edge(self, null_graph):
        assert await null_graph.has_edge("src", "tgt") is False

    @pytest.mark.asyncio
    async def test_node_degree(self, null_graph):
        assert await null_graph.node_degree("any") == 0

    @pytest.mark.asyncio
    async def test_edge_degree(self, null_graph):
        assert await null_graph.edge_degree("src", "tgt") == 0

    @pytest.mark.asyncio
    async def test_get_node(self, null_graph):
        assert await null_graph.get_node("any") is None

    @pytest.mark.asyncio
    async def test_get_edge(self, null_graph):
        assert await null_graph.get_edge("src", "tgt") is None

    @pytest.mark.asyncio
    async def test_get_node_edges(self, null_graph):
        assert await null_graph.get_node_edges("any") == []

    @pytest.mark.asyncio
    async def test_get_all_labels(self, null_graph):
        assert await null_graph.get_all_labels() == []

    @pytest.mark.asyncio
    async def test_get_all_nodes(self, null_graph):
        assert await null_graph.get_all_nodes() == []

    @pytest.mark.asyncio
    async def test_get_all_edges(self, null_graph):
        assert await null_graph.get_all_edges() == []

    @pytest.mark.asyncio
    async def test_get_popular_labels(self, null_graph):
        assert await null_graph.get_popular_labels(limit=10) == []

    @pytest.mark.asyncio
    async def test_search_labels(self, null_graph):
        assert await null_graph.search_labels("test", limit=10) == []

    @pytest.mark.asyncio
    async def test_get_knowledge_graph(self, null_graph):
        kg = await null_graph.get_knowledge_graph("test_label")
        assert isinstance(kg, KnowledgeGraph)
        assert kg.nodes == []
        assert kg.edges == []
        assert kg.is_truncated is False


class TestNullGraphStorageWrites:
    """All write operations should be no-ops (not raise)."""

    @pytest.mark.asyncio
    async def test_upsert_node(self, null_graph):
        await null_graph.upsert_node("n1", {"entity_type": "person"})

    @pytest.mark.asyncio
    async def test_upsert_edge(self, null_graph):
        await null_graph.upsert_edge("n1", "n2", {"weight": "1.0"})

    @pytest.mark.asyncio
    async def test_delete_node(self, null_graph):
        await null_graph.delete_node("n1")

    @pytest.mark.asyncio
    async def test_remove_nodes(self, null_graph):
        await null_graph.remove_nodes(["n1", "n2", "n3"])

    @pytest.mark.asyncio
    async def test_remove_edges(self, null_graph):
        await null_graph.remove_edges([("n1", "n2"), ("n3", "n4")])


class TestNullGraphStorageLifecycle:
    """Lifecycle methods should succeed silently."""

    @pytest.mark.asyncio
    async def test_initialize(self, null_graph):
        await null_graph.initialize()

    @pytest.mark.asyncio
    async def test_finalize(self, null_graph):
        await null_graph.finalize()

    @pytest.mark.asyncio
    async def test_index_done_callback(self, null_graph):
        await null_graph.index_done_callback()

    @pytest.mark.asyncio
    async def test_drop(self, null_graph):
        result = await null_graph.drop()
        assert result["status"] == "success"


class TestNullGraphStorageBatch:
    """Batch operations should return empty results."""

    @pytest.mark.asyncio
    async def test_get_nodes_batch(self, null_graph):
        assert await null_graph.get_nodes_batch(["n1", "n2"]) == {}

    @pytest.mark.asyncio
    async def test_node_degrees_batch(self, null_graph):
        assert await null_graph.node_degrees_batch(["n1", "n2"]) == {}

    @pytest.mark.asyncio
    async def test_edge_degrees_batch(self, null_graph):
        assert await null_graph.edge_degrees_batch([("n1", "n2")]) == {}

    @pytest.mark.asyncio
    async def test_get_edges_batch(self, null_graph):
        assert await null_graph.get_edges_batch([{"src": "n1", "tgt": "n2"}]) == {}

    @pytest.mark.asyncio
    async def test_get_nodes_edges_batch(self, null_graph):
        assert await null_graph.get_nodes_edges_batch(["n1"]) == {}


# ---------------------------------------------------------------------------
# graph_enabled KB tests (API-level via kb_client)
# ---------------------------------------------------------------------------


class TestGraphEnabledKBCreation:
    """Test KB creation with graph_enabled flag."""

    def test_create_kb_graph_enabled_default(self, kb_client):
        """Default: graph_enabled=True."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "graph-default"},
        )
        assert resp.status_code == 201
        assert resp.json()["graph_enabled"] is True

    def test_create_kb_graph_disabled(self, kb_client):
        """Explicitly set graph_enabled=False."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "no-graph", "graph_enabled": False},
        )
        assert resp.status_code == 201
        assert resp.json()["graph_enabled"] is False

    def test_create_kb_graph_enabled_explicit(self, kb_client):
        """Explicitly set graph_enabled=True."""
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "yes-graph", "graph_enabled": True},
        )
        assert resp.status_code == 201
        assert resp.json()["graph_enabled"] is True

    def test_list_kbs_shows_graph_enabled(self, kb_client):
        """List endpoint includes graph_enabled field."""
        kb_client.post("/api/v1/knowledgebases", json={"name": "list-test-graph", "graph_enabled": False})
        resp = kb_client.get("/api/v1/knowledgebases")
        assert resp.status_code == 200
        kbs = resp.json()["knowledgebases"]
        matching = [kb for kb in kbs if kb["name"] == "list-test-graph"]
        assert len(matching) == 1
        assert matching[0]["graph_enabled"] is False

    def test_get_kb_detail_shows_graph_enabled(self, kb_client):
        """Detail endpoint includes graph_enabled field."""
        create_resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "detail-test-graph", "graph_enabled": False},
        )
        kb_id = create_resp.json()["id"]
        resp = kb_client.get(f"/api/v1/knowledgebases/{kb_id}")
        assert resp.status_code == 200
        assert resp.json()["graph_enabled"] is False


class TestGraphDisabledGraphEndpoints:
    """Graph endpoints on a graph-disabled KB should return empty data."""

    @pytest.fixture
    def no_graph_kb_id(self, kb_client):
        resp = kb_client.post(
            "/api/v1/knowledgebases",
            json={"name": "no-graph-endpoints", "graph_enabled": False},
        )
        return resp.json()["id"]

    def test_graph_stats_empty(self, kb_client, no_graph_kb_id):
        resp = kb_client.get(f"/api/v1/knowledgebases/{no_graph_kb_id}/graph/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["node_count"] == 0
        assert data["edge_count"] == 0

    def test_graph_data_empty(self, kb_client, no_graph_kb_id):
        resp = kb_client.get(f"/api/v1/knowledgebases/{no_graph_kb_id}/graph")
        assert resp.status_code == 200
        data = resp.json()
        assert data["nodes"] == []
        assert data["edges"] == []

    def test_entity_not_found(self, kb_client, no_graph_kb_id):
        resp = kb_client.get(f"/api/v1/knowledgebases/{no_graph_kb_id}/graph/entities/anything")
        assert resp.status_code == 404

    def test_entity_exists_false(self, kb_client, no_graph_kb_id):
        resp = kb_client.get(f"/api/v1/knowledgebases/{no_graph_kb_id}/graph/entities/anything/exists")
        assert resp.status_code == 200
        assert resp.json()["exists"] is False

    def test_graph_labels_empty(self, kb_client, no_graph_kb_id):
        resp = kb_client.get(f"/api/v1/knowledgebases/{no_graph_kb_id}/graph/labels")
        assert resp.status_code == 200
        assert resp.json()["labels"] == []

    def test_popular_labels_empty(self, kb_client, no_graph_kb_id):
        resp = kb_client.get(f"/api/v1/knowledgebases/{no_graph_kb_id}/graph/labels/popular")
        assert resp.status_code == 200
        assert resp.json()["labels"] == []
