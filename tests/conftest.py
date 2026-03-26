"""Shared test fixtures for InfoRAG Phase 1 tests."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from inforag.config import Settings
from inforag.services.kb_manager import KnowledgebaseManager
from inforag.services.rag_service import RAGService


# ---------------------------------------------------------------------------
# Mock RAGService — avoids needing real LLM/embedding/parser backends
# ---------------------------------------------------------------------------


class MockRAGService(RAGService):
    """RAGService with all external dependencies mocked out."""

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self._initialized = True
        self.rag = MagicMock()
        self.rag.lightrag = MagicMock()
        self.rag.doc_parser = MagicMock()
        self.rag.doc_parser.check_installation.return_value = True
        self.rag.doc_parser.get_routing_info.return_value = {
            "parser": "text",
            "paddle_installed": True,
            "docling_installed": True,
            "routing": {
                "ppstructure": {
                    "formats": [".pdf", ".png", ".jpg"],
                    "capabilities": ["layout_analysis"],
                },
                "docling": {
                    "formats": [".docx", ".pptx", ".xlsx", ".html"],
                    "capabilities": ["office_documents"],
                },
            },
        }

        # Mock graph storage
        self._mock_kg = MockGraphStorage()
        self.rag.lightrag.chunk_entity_relation_graph = self._mock_kg

        # Mock doc_status storage
        self._mock_doc_status = MockDocStatusStorage()
        self.rag.lightrag.doc_status = self._mock_doc_status

        # Mock async methods
        self.rag.aquery = AsyncMock(return_value="This is a mocked RAG response.")
        self.rag.aquery_with_multimodal = AsyncMock(return_value="Multimodal response.")
        self.rag.aquery_vlm_enhanced = AsyncMock(return_value="VLM enhanced response.")
        self.rag.lightrag.aquery = AsyncMock(return_value="Context only response.")
        self.rag.lightrag.ainsert = AsyncMock()
        self.rag.lightrag.adelete_by_doc = AsyncMock()
        self.rag.process_document_complete = AsyncMock()
        self.rag.get_document_processing_status = MagicMock(return_value=None)
        self.rag.finalize_storages = AsyncMock()

    async def initialize(self):
        pass

    def start_processing(self, doc_id: str, file_path: str, **kwargs) -> None:
        """No-op: avoids asyncio.create_task() which hangs TestClient."""
        pass


class MockGraphStorage:
    """In-memory graph storage for testing."""

    def __init__(self):
        self._nodes: dict[str, dict] = {
            "ACME CORP": {
                "entity_type": "ORGANIZATION",
                "description": "A tech company",
                "source_id": "doc-1",
            },
            "JOHN DOE": {
                "entity_type": "PERSON",
                "description": "CEO of Acme",
                "source_id": "doc-1",
            },
            "NEW YORK": {
                "entity_type": "LOCATION",
                "description": "City in USA",
                "source_id": "doc-2",
            },
        }
        self._edges: list[tuple[str, str]] = [
            ("ACME CORP", "JOHN DOE"),
            ("JOHN DOE", "NEW YORK"),
        ]
        self._edge_data: dict[tuple[str, str], dict] = {
            ("ACME CORP", "JOHN DOE"): {
                "keywords": "CEO, founder",
                "weight": 1.0,
                "description": "leads",
            },
            ("JOHN DOE", "NEW YORK"): {
                "keywords": "lives in",
                "weight": 0.8,
                "description": "resides",
            },
        }

    async def get_all_nodes(self):
        # Real LightRAG returns list[dict] with 'id' key included
        return [{"id": k, **v} for k, v in self._nodes.items()]

    async def get_all_edges(self):
        # Real LightRAG returns list[dict] with 'source', 'target' keys
        return [
            {"source": src, "target": tgt, **self._edge_data.get((src, tgt), {})}
            for src, tgt in self._edges
        ]

    async def get_node(self, node_id: str):
        return self._nodes.get(node_id)

    async def get_edge(self, src: str, tgt: str):
        return self._edge_data.get((src, tgt))

    async def has_node(self, node_id: str):
        return node_id in self._nodes

    async def get_node_edges(self, node_id: str):
        """Return edges connected to a specific node — O(degree)."""
        result = []
        for src, tgt in self._edges:
            if src == node_id or tgt == node_id:
                result.append(
                    {"source": src, "target": tgt, **self._edge_data.get((src, tgt), {})}
                )
        return result

    async def get_all_labels(self):
        """Return all unique entity type labels."""
        return list({v.get("entity_type", "unknown") for v in self._nodes.values()})

    async def get_popular_labels(self, limit: int = 20):
        """Return labels sorted by count, most popular first."""
        counts: dict[str, int] = {}
        for v in self._nodes.values():
            et = v.get("entity_type", "unknown")
            counts[et] = counts.get(et, 0) + 1
        sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [{"label": k, "count": v} for k, v in sorted_items]


class MockDocStatusStorage:
    """In-memory doc status storage for testing."""

    def __init__(self):
        self._docs: dict[str, dict] = {}

    async def get_all(self):
        return self._docs

    def add_doc(self, doc_id: str, data: dict):
        self._docs[doc_id] = data


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_dirs(tmp_path):
    """Create temporary directories for uploads, storage, parser output, KB storage."""
    dirs = {
        "working_dir": str(tmp_path / "rag_storage"),
        "upload_dir": str(tmp_path / "uploads"),
        "parser_output_dir": str(tmp_path / "parser_output"),
        "kb_storage_dir": str(tmp_path / "knowledgebases"),
    }
    for d in dirs.values():
        Path(d).mkdir(parents=True, exist_ok=True)
    return dirs


@pytest.fixture
def test_settings(tmp_dirs):
    """Settings pointing to temp directories, no auth."""
    return Settings(
        working_dir=tmp_dirs["working_dir"],
        upload_dir=tmp_dirs["upload_dir"],
        parser_output_dir=tmp_dirs["parser_output_dir"],
        kb_storage_dir=tmp_dirs["kb_storage_dir"],
        parser="text",
        api_key="",
        llm_api_key="test-key",
        llm_model="test-model",
    )


@pytest.fixture
def test_settings_with_auth(tmp_dirs):
    """Settings with API key auth enabled."""
    return Settings(
        working_dir=tmp_dirs["working_dir"],
        upload_dir=tmp_dirs["upload_dir"],
        parser_output_dir=tmp_dirs["parser_output_dir"],
        kb_storage_dir=tmp_dirs["kb_storage_dir"],
        parser="text",
        api_key="test-secret-key-123",
        llm_api_key="test-key",
        llm_model="test-model",
    )


@pytest.fixture
def mock_rag_service(test_settings):
    return MockRAGService(test_settings)


@pytest.fixture
def mock_rag_service_with_auth(test_settings_with_auth):
    return MockRAGService(test_settings_with_auth)


def _make_client(rag_service, test_settings):
    """Helper to create a TestClient with injected dependencies."""
    import inforag.config as cfg
    import inforag.dependencies as deps
    from inforag.main import create_app

    original_settings = cfg.settings
    original_service = deps._rag_service

    cfg.settings = test_settings
    deps._rag_service = rag_service

    with patch.object(deps, "settings", test_settings):
        app = create_app()
        client = TestClient(app, raise_server_exceptions=False)
        yield client

    cfg.settings = original_settings
    deps._rag_service = original_service


@pytest.fixture
def client(mock_rag_service, test_settings):
    """TestClient with mocked RAG service, no auth required."""
    yield from _make_client(mock_rag_service, test_settings)


@pytest.fixture
def auth_client(mock_rag_service_with_auth, test_settings_with_auth):
    """TestClient with API key auth enabled."""
    yield from _make_client(mock_rag_service_with_auth, test_settings_with_auth)


@pytest.fixture
def sample_pdf_bytes():
    return b"%PDF-1.4 fake pdf content for testing"


@pytest.fixture
def sample_docx_bytes():
    return b"PK\x03\x04 fake docx content for testing"


# ---------------------------------------------------------------------------
# Mock KnowledgebaseManager
# ---------------------------------------------------------------------------


class MockKBManager(KnowledgebaseManager):
    """KnowledgebaseManager with no real RAG/disk dependencies."""

    def __init__(self, settings: Settings, database=None):
        super().__init__(settings, database=database)
        self._next_doc_id = "doc-abc123000001"

    async def initialize(self):
        pass  # No disk scanning

    def _generate_doc_id(self, filename: str) -> str:
        """Deterministic doc IDs for testing."""
        doc_id = self._next_doc_id
        num = int(self._next_doc_id.split("-")[1], 16) + 1
        self._next_doc_id = f"doc-{num:012x}"
        return doc_id

    def start_processing(self, kb, doc_id: str, file_path: str, parse_method: str = "auto") -> None:
        """No-op: avoids asyncio.create_task() which hangs TestClient."""
        pass


@pytest.fixture
def mock_kb_manager(test_settings):
    return MockKBManager(test_settings)


def _make_kb_client(kb_manager, test_settings):
    """Helper to create a TestClient with injected KB manager."""
    import inforag.config as cfg
    import inforag.dependencies as deps
    from inforag.main import create_app

    original_settings = cfg.settings
    original_service = deps._rag_service
    original_kb = deps._kb_manager

    cfg.settings = test_settings
    deps._rag_service = MagicMock()
    deps._rag_service._initialized = True
    deps._rag_service.rag = MagicMock()
    deps._rag_service.is_ready = True
    deps._kb_manager = kb_manager

    with patch.object(deps, "settings", test_settings):
        app = create_app()
        client = TestClient(app, raise_server_exceptions=False)
        yield client

    cfg.settings = original_settings
    deps._rag_service = original_service
    deps._kb_manager = original_kb


@pytest.fixture
def kb_client(mock_kb_manager, test_settings):
    """TestClient with mocked KB manager, no auth required."""
    yield from _make_kb_client(mock_kb_manager, test_settings)
