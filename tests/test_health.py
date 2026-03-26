"""Tests for health and config endpoints."""


class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "uptime_seconds" in data
        assert "components" in data

    def test_health_contains_rag_engine_component(self, client):
        data = client.get("/api/v1/health").json()
        assert "rag_engine" in data["components"]
        assert data["components"]["rag_engine"]["status"] == "ok"

    def test_health_contains_parser_component(self, client):
        data = client.get("/api/v1/health").json()
        assert "parser" in data["components"]
        assert data["components"]["parser"]["status"] == "ok"
        assert data["components"]["parser"]["type"] == "text"

    def test_readiness_returns_ready(self, client):
        resp = client.get("/api/v1/health/ready")
        assert resp.status_code == 200


class TestConfig:
    def test_config_returns_200(self, client):
        resp = client.get("/api/v1/config")
        assert resp.status_code == 200
        data = resp.json()
        assert "version" in data
        assert data["parser"] == "text"

    def test_config_contains_model_info(self, client):
        data = client.get("/api/v1/config").json()
        assert "llm_model" in data
        assert "embedding_model" in data
        assert "vision_model" in data

    def test_config_does_not_expose_secrets(self, client):
        data = client.get("/api/v1/config").json()
        raw = str(data)
        assert "api_key" not in raw.lower() or "test-key" not in raw

    def test_config_parsers_returns_routing_info(self, client):
        resp = client.get("/api/v1/config/parsers")
        assert resp.status_code == 200
        data = resp.json()
        assert data["parser"] == "text"
        assert "routing" in data
        assert "ppstructure" in data["routing"]
        assert "docling" in data["routing"]

    def test_config_parsers_shows_installed_status(self, client):
        data = client.get("/api/v1/config/parsers").json()
        assert data["paddle_installed"] is True
        assert data["docling_installed"] is True
