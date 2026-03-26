"""Storage backend registry — metadata about all LightRAG storage dimensions.

LightRAG has 4 storage dimensions (vector, graph, KV, doc_status), each with
file-based defaults and optional remote backends (PostgreSQL, Neo4j, MongoDB,
Redis).  This module provides a registry describing every backend so that
InfoRAG can:

1. Pass the correct class name strings to LightRAG via ``lightrag_kwargs``.
2. Expose a ``/api/v1/config/storage-backends`` health endpoint.
3. Determine whether the deployment is "scaling ready" (all backends remote).

LightRAG reads backend-specific connection env vars (``NEO4J_URI``,
``POSTGRES_USER``, etc.) directly from the environment.  InfoRAG only needs to
forward the class name strings.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StorageBackendInfo:
    """Describes a single storage backend option."""

    name: str
    class_name: str
    is_local: bool
    required_env_vars: list[str] = field(default_factory=list)
    description: str = ""


# ---------------------------------------------------------------------------
# Vector backends (re-exported from vector_backends.py for backward compat)
# ---------------------------------------------------------------------------

VECTOR_BACKENDS: dict[str, StorageBackendInfo] = {
    "NanoVectorDBStorage": StorageBackendInfo(
        name="NanoVectorDB",
        class_name="NanoVectorDBStorage",
        is_local=True,
        description="File-based vector DB (default). No external dependencies.",
    ),
    "FaissVectorDBStorage": StorageBackendInfo(
        name="FAISS",
        class_name="FaissVectorDBStorage",
        is_local=True,
        description="Facebook AI Similarity Search. File-based, high performance.",
    ),
    "PGVectorStorage": StorageBackendInfo(
        name="PostgreSQL/pgvector",
        class_name="PGVectorStorage",
        is_local=False,
        required_env_vars=["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
        description="PostgreSQL with pgvector extension.",
    ),
    "MilvusVectorDBStorage": StorageBackendInfo(
        name="Milvus",
        class_name="MilvusVectorDBStorage",
        is_local=False,
        required_env_vars=["MILVUS_URI"],
        description="Milvus vector database.",
    ),
    "QdrantVectorDBStorage": StorageBackendInfo(
        name="Qdrant",
        class_name="QdrantVectorDBStorage",
        is_local=False,
        required_env_vars=["QDRANT_URL"],
        description="Qdrant vector search engine.",
    ),
    "MongoVectorDBStorage": StorageBackendInfo(
        name="MongoDB Atlas",
        class_name="MongoVectorDBStorage",
        is_local=False,
        required_env_vars=["MONGO_URI", "MONGO_DATABASE"],
        description="MongoDB Atlas Vector Search.",
    ),
    "WeaviateVectorDBStorage": StorageBackendInfo(
        name="Weaviate",
        class_name="WeaviateVectorDBStorage",
        is_local=False,
        required_env_vars=["WEAVIATE_URL"],
        description="Weaviate vector database. Requires: pip install weaviate-client>=4.0.0",
    ),
    "ElasticVectorDBStorage": StorageBackendInfo(
        name="Elasticsearch",
        class_name="ElasticVectorDBStorage",
        is_local=False,
        required_env_vars=["ELASTICSEARCH_URL"],
        description="Elasticsearch with dense_vector. Requires: pip install elasticsearch[async]>=8.0.0",
    ),
}

# ---------------------------------------------------------------------------
# Graph backends
# ---------------------------------------------------------------------------

GRAPH_BACKENDS: dict[str, StorageBackendInfo] = {
    "NetworkXStorage": StorageBackendInfo(
        name="NetworkX",
        class_name="NetworkXStorage",
        is_local=True,
        description="File-based graph (default). Stores .graphml files locally.",
    ),
    "Neo4JStorage": StorageBackendInfo(
        name="Neo4j",
        class_name="Neo4JStorage",
        is_local=False,
        required_env_vars=["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"],
        description="Neo4j graph database.",
    ),
    "PGGraphStorage": StorageBackendInfo(
        name="PostgreSQL",
        class_name="PGGraphStorage",
        is_local=False,
        required_env_vars=["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
        description="PostgreSQL-backed graph storage.",
    ),
    "MongoGraphStorage": StorageBackendInfo(
        name="MongoDB",
        class_name="MongoGraphStorage",
        is_local=False,
        required_env_vars=["MONGO_URI", "MONGO_DATABASE"],
        description="MongoDB-backed graph storage.",
    ),
    "NullGraphStorage": StorageBackendInfo(
        name="Null (Graph Disabled)",
        class_name="NullGraphStorage",
        is_local=True,
        description="No-op graph storage used internally when graph extraction is disabled per-KB.",
    ),
}

# ---------------------------------------------------------------------------
# KV (key-value) backends
# ---------------------------------------------------------------------------

KV_BACKENDS: dict[str, StorageBackendInfo] = {
    "JsonKVStorage": StorageBackendInfo(
        name="JSON Files",
        class_name="JsonKVStorage",
        is_local=True,
        description="File-based JSON KV store (default). 7 JSON files per instance.",
    ),
    "PGKVStorage": StorageBackendInfo(
        name="PostgreSQL",
        class_name="PGKVStorage",
        is_local=False,
        required_env_vars=["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
        description="PostgreSQL-backed KV storage.",
    ),
    "MongoKVStorage": StorageBackendInfo(
        name="MongoDB",
        class_name="MongoKVStorage",
        is_local=False,
        required_env_vars=["MONGO_URI", "MONGO_DATABASE"],
        description="MongoDB-backed KV storage.",
    ),
    "RedisKVStorage": StorageBackendInfo(
        name="Redis",
        class_name="RedisKVStorage",
        is_local=False,
        required_env_vars=["REDIS_URI"],
        description="Redis-backed KV storage.",
    ),
}

# ---------------------------------------------------------------------------
# Doc-status backends
# ---------------------------------------------------------------------------

DOC_STATUS_BACKENDS: dict[str, StorageBackendInfo] = {
    "JsonDocStatusStorage": StorageBackendInfo(
        name="JSON File",
        class_name="JsonDocStatusStorage",
        is_local=True,
        description="File-based doc_status.json (default).",
    ),
    "PGDocStatusStorage": StorageBackendInfo(
        name="PostgreSQL",
        class_name="PGDocStatusStorage",
        is_local=False,
        required_env_vars=["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
        description="PostgreSQL-backed document status storage.",
    ),
    "MongoDocStatusStorage": StorageBackendInfo(
        name="MongoDB",
        class_name="MongoDocStatusStorage",
        is_local=False,
        required_env_vars=["MONGO_URI", "MONGO_DATABASE"],
        description="MongoDB-backed document status storage.",
    ),
    "RedisDocStatusStorage": StorageBackendInfo(
        name="Redis",
        class_name="RedisDocStatusStorage",
        is_local=False,
        required_env_vars=["REDIS_URI"],
        description="Redis-backed document status storage.",
    ),
}

# ---------------------------------------------------------------------------
# All registries by dimension name
# ---------------------------------------------------------------------------

ALL_REGISTRIES: dict[str, dict[str, StorageBackendInfo]] = {
    "vector": VECTOR_BACKENDS,
    "graph": GRAPH_BACKENDS,
    "kv": KV_BACKENDS,
    "doc_status": DOC_STATUS_BACKENDS,
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def is_local_storage(class_name: str) -> bool:
    """Return True if *class_name* is a file-based (local) backend."""
    for registry in ALL_REGISTRIES.values():
        info = registry.get(class_name)
        if info is not None:
            return info.is_local
    # Unknown backend — assume local (conservative for scaling_ready check)
    return True


def get_storage_info(dimension: str, class_name: str) -> StorageBackendInfo | None:
    """Look up backend info by dimension and class name."""
    registry = ALL_REGISTRIES.get(dimension)
    if registry is None:
        return None
    return registry.get(class_name)


def get_all_storage_info(
    vector_storage: str,
    graph_storage: str,
    kv_storage: str,
    doc_status_storage: str,
) -> dict:
    """Return a summary of all 4 storage dimensions with current selections.

    Used by the ``/api/v1/config/storage-backends`` endpoint.
    """
    active_map = {
        "vector": vector_storage,
        "graph": graph_storage,
        "kv": kv_storage,
        "doc_status": doc_status_storage,
    }

    import os

    dimensions = {}
    all_remote = True

    for dim, registry in ALL_REGISTRIES.items():
        active_cls = active_map[dim]
        active_info = registry.get(active_cls)
        is_active_local = active_info.is_local if active_info else True

        if is_active_local:
            all_remote = False

        backends = []
        for cls_name, info in registry.items():
            env_status = {
                var: os.environ.get(var) is not None
                for var in info.required_env_vars
            }
            backends.append({
                "name": info.name,
                "class_name": info.class_name,
                "is_local": info.is_local,
                "is_active": cls_name == active_cls,
                "required_env_vars": info.required_env_vars,
                "env_vars_configured": env_status,
                "description": info.description,
            })

        dimensions[dim] = {
            "active": active_cls,
            "is_local": is_active_local,
            "backends": backends,
        }

    return {
        **dimensions,
        "all_remote": all_remote,
        "scaling_ready": all_remote,
    }
