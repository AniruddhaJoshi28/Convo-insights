import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from inforag.storage.weaviate_vector import (
    WeaviateVectorDBStorage,
)

# ---------------------------------------------------------------------
# Local fixtures (Weaviate-specific, NOT shared)
# ---------------------------------------------------------------------


@pytest.fixture
def weaviate_global_config():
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
            # deterministic embeddings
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
async def test_initialize_creates_collection(
    weaviate_global_config,
    fake_embedding_func,
):
    mock_client = MagicMock()
    mock_collections = mock_client.collections
    mock_collections.exists.return_value = False

    def fake_connect(**kwargs):
        return mock_client

    with patch(
        "inforag.storage.weaviate_vector.weaviate.connect_to_custom",
        side_effect=fake_connect,
    ):
        storage = WeaviateVectorDBStorage(
            namespace="test",
            global_config=weaviate_global_config,
            embedding_func=fake_embedding_func,
            meta_fields={"source"},
        )

        await storage.initialize()

    mock_collections.create.assert_called_once()
    args, kwargs = mock_collections.create.call_args
    assert kwargs["name"].startswith("Lightrag_vdb_test")


@pytest.mark.asyncio
async def test_upsert_inserts_objects(
    weaviate_global_config,
    fake_embedding_func,
    sample_vector_data,
):
    storage = WeaviateVectorDBStorage(
        namespace="test",
        global_config=weaviate_global_config,
        embedding_func=fake_embedding_func,
        meta_fields={"source"},
    )

    mock_collection = MagicMock()
    storage._collection = mock_collection
    storage._initialized = True

    await storage.upsert(sample_vector_data)

    mock_collection.data.insert_many.assert_called_once()

    objects = mock_collection.data.insert_many.call_args.args[0]
    assert len(objects) == 2

    obj = objects[0]
    assert obj.properties["original_id"] == "id1"
    assert obj.properties["source"] == "doc1"
    assert obj.vector == [0.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_query_applies_similarity_threshold(
    weaviate_global_config,
    fake_embedding_func,
):
    storage = WeaviateVectorDBStorage(
        namespace="test",
        global_config=weaviate_global_config,
        embedding_func=fake_embedding_func,
        meta_fields=set(),
    )

    # similarity = 1 - distance
    good_obj = MagicMock()
    good_obj.metadata.distance = 0.2  # similarity = 0.8
    good_obj.properties = {
        "original_id": "id-good",
        "created_at": 123.0,
    }

    bad_obj = MagicMock()
    bad_obj.metadata.distance = 0.6  # similarity = 0.4 (filtered out)
    bad_obj.properties = {
        "original_id": "id-bad",
        "created_at": 456.0,
    }

    mock_collection = MagicMock()
    mock_collection.query.near_vector.return_value.objects = [
        good_obj,
        bad_obj,
    ]

    storage._collection = mock_collection
    storage._initialized = True

    results = await storage.query("test query", top_k=10)

    assert len(results) == 1
    assert results[0]["id"] == "id-good"
    assert results[0]["distance"] > 0.7