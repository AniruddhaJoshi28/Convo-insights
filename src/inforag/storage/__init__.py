"""InfoRAG custom storage backends.

Registers external vector adapters (Weaviate, Elasticsearch) in LightRAG's
STORAGES registry at import time.  Uses absolute module paths so that
LightRAG's ``lazy_external_import`` resolves them via standard
``importlib.import_module`` — no LightRAG source modifications needed.
"""

from inforag.storage.null_graph import NullGraphStorage

# ---------------------------------------------------------------------------
# Register external vector adapters in LightRAG's STORAGES dict.
# These entries are lazy — the adapter modules are only imported when
# LightRAG actually instantiates the storage class, so weaviate-client
# and elasticsearch packages are NOT required at import time.
# ---------------------------------------------------------------------------

try:
    from lightrag.kg import STORAGES

    STORAGES["WeaviateVectorDBStorage"] = "inforag.storage.weaviate_vector"
    STORAGES["ElasticVectorDBStorage"] = "inforag.storage.elastic_vector"
except (ImportError, AttributeError):
    pass  # LightRAG not available or STORAGES dict not present

__all__ = ["NullGraphStorage"]
