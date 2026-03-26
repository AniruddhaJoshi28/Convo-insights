"""Tests for KB-scoped knowledge graph endpoints."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.conftest import MockGraphStorage


class TestKBGraphStats:
    @pytest.fixture(autouse=True)
    def setup_kb_with_graph(self, kb_client, mock_kb_manager):
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Graph KB"})
        self.kb_id = resp.json()["id"]

        kb = mock_kb_manager.get_kb(self.kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.lightrag.chunk_entity_relation_graph = MockGraphStorage()

    def test_graph_stats_returns_200(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["node_count"] == 3
        assert data["edge_count"] == 2
        assert "entity_types" in data
        assert data["entity_types"]["ORGANIZATION"] == 1
        assert data["entity_types"]["PERSON"] == 1
        assert data["entity_types"]["LOCATION"] == 1

    def test_graph_stats_nonexistent_kb_returns_404(self, kb_client):
        resp = kb_client.get("/api/v1/knowledgebases/kb-nonexistent/graph/stats")
        assert resp.status_code == 404


class TestKBGraphData:
    @pytest.fixture(autouse=True)
    def setup_kb_with_graph(self, kb_client, mock_kb_manager):
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "GraphData KB"})
        self.kb_id = resp.json()["id"]

        kb = mock_kb_manager.get_kb(self.kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.lightrag.chunk_entity_relation_graph = MockGraphStorage()

    def test_graph_data_returns_200(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["nodes"]) == 3
        assert len(data["edges"]) == 2
        assert "stats" in data

    def test_graph_data_with_max_nodes(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph?max_nodes=1")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["nodes"]) == 1


class TestKBGraphLabels:
    @pytest.fixture(autouse=True)
    def setup_kb_with_graph(self, kb_client, mock_kb_manager):
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Labels KB"})
        self.kb_id = resp.json()["id"]

        kb = mock_kb_manager.get_kb(self.kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.lightrag.chunk_entity_relation_graph = MockGraphStorage()

    def test_labels_returns_200(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph/labels")
        assert resp.status_code == 200
        data = resp.json()
        assert "labels" in data
        labels = data["labels"]
        assert "ORGANIZATION" in labels
        assert "PERSON" in labels
        assert "LOCATION" in labels

    def test_popular_labels_returns_200(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph/labels/popular")
        assert resp.status_code == 200
        data = resp.json()
        assert "labels" in data
        assert len(data["labels"]) <= 10

    def test_popular_labels_with_limit(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph/labels/popular?limit=2")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["labels"]) <= 2


class TestKBGraphSubgraph:
    @pytest.fixture(autouse=True)
    def setup_kb_with_graph(self, kb_client, mock_kb_manager):
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Subgraph KB"})
        self.kb_id = resp.json()["id"]

        kb = mock_kb_manager.get_kb(self.kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.lightrag.chunk_entity_relation_graph = MockGraphStorage()

    def test_subgraph_returns_200(self, kb_client):
        resp = kb_client.get(
            f"/api/v1/knowledgebases/{self.kb_id}/graph/subgraph?entity_name=JOHN DOE"
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "nodes" in data
        assert "edges" in data

    def test_subgraph_nonexistent_entity(self, kb_client):
        resp = kb_client.get(
            f"/api/v1/knowledgebases/{self.kb_id}/graph/subgraph?entity_name=NOBODY"
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["nodes"] == []


class TestKBGraphEntity:
    @pytest.fixture(autouse=True)
    def setup_kb_with_graph(self, kb_client, mock_kb_manager):
        resp = kb_client.post("/api/v1/knowledgebases", json={"name": "Entity KB"})
        self.kb_id = resp.json()["id"]

        kb = mock_kb_manager.get_kb(self.kb_id)
        kb._initialized = True
        kb.rag = MagicMock()
        kb.rag.lightrag = MagicMock()
        kb.rag.lightrag.chunk_entity_relation_graph = MockGraphStorage()

    def test_get_entity_returns_200(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph/entities/ACME CORP")
        assert resp.status_code == 200
        data = resp.json()
        assert data["entity"]["id"] == "ACME CORP"
        assert data["entity"]["entity_type"] == "ORGANIZATION"
        assert len(data["neighbors"]) >= 1
        assert len(data["edges"]) >= 1

    def test_get_nonexistent_entity_returns_404(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph/entities/NOBODY")
        assert resp.status_code == 404

    def test_entity_exists_returns_200(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph/entities/ACME CORP/exists")
        assert resp.status_code == 200
        assert resp.json()["exists"] is True

    def test_entity_not_exists(self, kb_client):
        resp = kb_client.get(f"/api/v1/knowledgebases/{self.kb_id}/graph/entities/NOBODY/exists")
        assert resp.status_code == 200
        assert resp.json()["exists"] is False
