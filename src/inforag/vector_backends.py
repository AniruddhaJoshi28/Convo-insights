"""Vector DB backend registry — metadata about LightRAG-supported vector stores."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VectorBackendInfo:
    """Describes a vector DB backend supported by LightRAG."""

    name: str
    class_name: str
    supports_native_metadata_filter: bool
    required_env_vars: list[str] = field(default_factory=list)
    optional_dependencies: list[str] = field(default_factory=list)
    description: str = ""


VECTOR_BACKENDS: dict[str, VectorBackendInfo] = {
    "NanoVectorDBStorage": VectorBackendInfo(
        name="NanoVectorDB",
        class_name="NanoVectorDBStorage",
        supports_native_metadata_filter=False,
        required_env_vars=[],
        optional_dependencies=[],
        description="File-based vector DB (default). No external dependencies.",
    ),
    "FaissVectorDBStorage": VectorBackendInfo(
        name="FAISS",
        class_name="FaissVectorDBStorage",
        supports_native_metadata_filter=False,
        required_env_vars=[],
        optional_dependencies=["faiss-cpu"],
        description="Facebook AI Similarity Search. File-based, high performance.",
    ),
    "PGVectorStorage": VectorBackendInfo(
        name="PostgreSQL/pgvector",
        class_name="PGVectorStorage",
        supports_native_metadata_filter=True,
        required_env_vars=["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
        optional_dependencies=["asyncpg", "pgvector"],
        description="PostgreSQL with pgvector extension.",
    ),
    "MilvusVectorDBStorage": VectorBackendInfo(
        name="Milvus",
        class_name="MilvusVectorDBStorage",
        supports_native_metadata_filter=True,
        required_env_vars=["MILVUS_URI"],
        optional_dependencies=["pymilvus"],
        description="Milvus vector database.",
    ),
    "QdrantVectorDBStorage": VectorBackendInfo(
        name="Qdrant",
        class_name="QdrantVectorDBStorage",
        supports_native_metadata_filter=True,
        required_env_vars=["QDRANT_URL"],
        optional_dependencies=["qdrant-client"],
        description="Qdrant vector search engine with native metadata filtering.",
    ),
    "MongoVectorDBStorage": VectorBackendInfo(
        name="MongoDB Atlas",
        class_name="MongoVectorDBStorage",
        supports_native_metadata_filter=True,
        required_env_vars=["MONGO_URI", "MONGO_DATABASE"],
        optional_dependencies=["pymongo"],
        description="MongoDB Atlas Vector Search.",
    ),
    "WeaviateVectorDBStorage": VectorBackendInfo(
        name="Weaviate",
        class_name="WeaviateVectorDBStorage",
        supports_native_metadata_filter=True,
        required_env_vars=["WEAVIATE_URL"],
        optional_dependencies=["weaviate-client>=4.0.0"],
        description="Weaviate vector database with native metadata filtering.",
    ),
    "ElasticVectorDBStorage": VectorBackendInfo(
        name="Elasticsearch",
        class_name="ElasticVectorDBStorage",
        supports_native_metadata_filter=True,
        required_env_vars=["ELASTICSEARCH_URL"],
        optional_dependencies=["elasticsearch[async]>=8.0.0"],
        description="Elasticsearch dense_vector KNN search with metadata filtering.",
    )
}


def get_backend_info(class_name: str) -> VectorBackendInfo | None:
    """Look up backend info by LightRAG class name."""
    return VECTOR_BACKENDS.get(class_name)


def current_backend_supports_native_filter(class_name: str) -> bool:
    """Check whether the configured backend supports native metadata filtering."""
    info = VECTOR_BACKENDS.get(class_name)
    return info.supports_native_metadata_filter if info else False
