import pytest
from unittest.mock import AsyncMock, patch

from inforag.storage.elastic_vector import (
    ElasticVectorDBStorage,
)

# ---------------------------------------------------------------------
# Local fixtures (DO NOT belong in shared conftest)
# ---------------------------------------------------------------------


@pytest.fixture
def elastic_global_config():
    return {
        "embedding_batch_num": 2,
        "vector_db_storage_cls_kwargs": {
            "cosine_better_than_threshold": 0.7,
        },
    }


@pytest.fixture
def fake_embedding_func():
    class FakeEmbedding:
        embedding_dim = 3

        async def __call__(self, texts):
            # deterministic embeddings for assertions
            return [[float(i), 0.0, 0.0] for i in range(len(texts))]

    return FakeEmbedding()


@pytest.fixture
def sample_vector_data():
    return {
        "id1": {"content": "hello", "source": "doc1"},
        "id2": {"content": "world", "source": "doc2"},
    }


# ---------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_initialize_creates_index(
    elastic_global_config,
    fake_embedding_func,
):
    storage = ElasticVectorDBStorage(
        namespace="test",
        global_config=elastic_global_config,
        embedding_func=fake_embedding_func,
        meta_fields={"source"},
    )

    mock_client = AsyncMock()
    mock_client.indices.exists.return_value = False

    with patch(
        "inforag.storage.elastic_vector.AsyncElasticsearch",
        return_value=mock_client,
    ):
        await storage.initialize()

    mock_client.indices.exists.assert_called_once_with(
        index=storage.index_name
    )

    mock_client.indices.create.assert_called_once()

    body = mock_client.indices.create.call_args.kwargs["body"]
    properties = body["mappings"]["properties"]

    assert properties["vector"]["dims"] == 3
    assert "source" in properties


@pytest.mark.asyncio
async def test_upsert_batches_and_bulk_inserts(
    elastic_global_config,
    fake_embedding_func,
    sample_vector_data,
):
    storage = ElasticVectorDBStorage(
        namespace="test",
        global_config=elastic_global_config,
        embedding_func=fake_embedding_func,
        meta_fields={"source"},
    )

    # Bypass initialize() — unit test only
    storage._client = AsyncMock()
    storage._initialized = True

    with patch(
        "inforag.storage.elastic_vector.async_bulk",
        new_callable=AsyncMock,
    ) as mock_bulk:
        await storage.upsert(sample_vector_data)

    assert mock_bulk.called

    actions = mock_bulk.call_args.args[1]
    assert len(actions) == 2

    doc = actions[0]["_source"]
    assert doc["workspace_id"] == "_default"
    assert doc["original_id"] == "id1"
    assert doc["vector"] == [0.0, 0.0, 0.0]
    assert doc["source"] == "doc1"