# src/inforag/bootstrap_storages.py

"""
Bootstrap custom vector storages (Elastic, Weaviate) into LightRAG's registry.

- Registers vector adapters by class name -> module path.
- Declares environment requirements for each.
- Verifies against the registry contract (required methods).
- Safe to call multiple times (idempotent).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Import the LightRAG registry dicts and verifier
# If your project keeps its own registry wrapper, adjust imports accordingly.
from lightrag.kg import (
    STORAGE_IMPLEMENTATIONS,
    STORAGES,
    STORAGE_ENV_REQUIREMENTS,
    verify_storage_implementation,
)

# ---- Class names and module paths (absolute paths, importable from PYTHONPATH) ----
ELASTIC_VECTOR_CLASS = "ElasticVectorDBStorage"
ELASTIC_VECTOR_MODULE = "inforag.storage.elastic_vector"

WEAVIATE_VECTOR_CLASS = "WeaviateVectorDBStorage"
WEAVIATE_VECTOR_MODULE = "inforag.storage.weaviate_vector"


def _safe_append(lst: list[str], value: str) -> None:
    """Append only if missing."""
    if value not in lst:
        lst.append(value)


def register_elastic_vector() -> None:
    """
    Register Elastic vector adapter in the VECTOR_STORAGE registry.
    Expects async/sync adapter implementation at inforag.storage.elastic_vector
    with class ElasticVectorDBStorage implementing ['query', 'upsert'].
    """
    impls = STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]
    _safe_append(impls, ELASTIC_VECTOR_CLASS)

    # Class name -> module path mapping
    STORAGES[ELASTIC_VECTOR_CLASS] = ELASTIC_VECTOR_MODULE

    # Declare env requirements (adapter can support either API key OR basic auth)
    # For your Docker setup (HTTP + basic auth) these are sufficient.
    STORAGE_ENV_REQUIREMENTS[ELASTIC_VECTOR_CLASS] = [
        "ELASTICSEARCH_URL",
        # Provide either API key OR username/password:
        # "ELASTICSEARCH_API_KEY",
        "ELASTICSEARCH_USERNAME",
        "ELASTICSEARCH_PASSWORD",
        # Optional for TLS deployments:
        # "ELASTICSEARCH_CA_CERT",
        # "ELASTICSEARCH_VERIFY_CERTS",
    ]

    # Sanity check: will raise if not in implementations or required_methods mismatch
    verify_storage_implementation("VECTOR_STORAGE", ELASTIC_VECTOR_CLASS)
    logger.info("[bootstrap] Registered %s -> %s", ELASTIC_VECTOR_CLASS, ELASTIC_VECTOR_MODULE)


def register_weaviate_vector() -> None:
    """
    Register Weaviate vector adapter in the VECTOR_STORAGE registry.
    Expects implementation at inforag.storage.weaviate_vector
    with class WeaviateVectorDBStorage implementing ['query', 'upsert'].
    """
    impls = STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]
    _safe_append(impls, WEAVIATE_VECTOR_CLASS)

    STORAGES[WEAVIATE_VECTOR_CLASS] = WEAVIATE_VECTOR_MODULE

    # Typical env for Weaviate (adjust to your adapter)
    STORAGE_ENV_REQUIREMENTS[WEAVIATE_VECTOR_CLASS] = [
        "WEAVIATE_URL",
        # "WEAVIATE_API_KEY",        # uncomment if your cluster uses API key
        # "WEAVIATE_GRPC_PORT",      # if your adapter uses gRPC
        # "WEAVIATE_SCOPES",         # optional
    ]

    verify_storage_implementation("VECTOR_STORAGE", WEAVIATE_VECTOR_CLASS)
    logger.info("[bootstrap] Registered %s -> %s", WEAVIATE_VECTOR_CLASS, WEAVIATE_VECTOR_MODULE)


def bootstrap_storage_registry() -> None:
    """
    Call this once during startup, BEFORE init_rag_service().
    Idempotent: safe to call multiple times.
    """
    # Optional: verify a built-in you rely on (Qdrant) without failing startup
    try:
        verify_storage_implementation("VECTOR_STORAGE", "QdrantVectorDBStorage")
        logger.info("[bootstrap] Verified built-in QdrantVectorDBStorage")
    except Exception as e:
        logger.debug("[bootstrap] QdrantVectorDBStorage not present or not declared: %s", e)

    # Register custom adapters
    try:
        register_elastic_vector()
    except Exception as e:
        logger.exception("[bootstrap] Elastic registration failed: %s", e)

    try:
        register_weaviate_vector()
    except Exception as e:
        logger.debug("[bootstrap] Weaviate registration skipped or failed: %s", e)

    logger.info("[bootstrap] Custom storage registry bootstrap completed.")