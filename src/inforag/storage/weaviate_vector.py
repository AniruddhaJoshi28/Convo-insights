"""Weaviate vector storage adapter for LightRAG.

Implements BaseVectorStorage using Weaviate v4 Python client.
Registered as an external adapter — no LightRAG source modifications needed.

Env vars:
    WEAVIATE_URL: HTTP endpoint (default: http://localhost:8080)
    WEAVIATE_API_KEY: API key for authentication (optional)
    WEAVIATE_GRPC_HOST: gRPC host for batch performance (optional)
    WEAVIATE_GRPC_PORT: gRPC port (default: 50051)

Install: pip install weaviate-client>=4.0.0
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from lightrag.base import BaseVectorStorage

logger = logging.getLogger(__name__)

try:
    import weaviate
    from weaviate.classes.config import Configure, DataType, Property
    from weaviate.classes.data import DataObject
    from weaviate.classes.query import Filter, MetadataQuery

    HAS_WEAVIATE = True
except ImportError:
    HAS_WEAVIATE = False

# Deterministic UUID namespace for converting string IDs to Weaviate UUIDs
_WV_UUID_NS = uuid.UUID("a4e4b6c8-7d3f-4a91-b8c2-9e1f0a2b3c4d")


@dataclass
class WeaviateVectorDBStorage(BaseVectorStorage):
    """Weaviate vector storage backend for LightRAG."""

    def __init__(self, namespace, global_config, embedding_func,
                 workspace=None, meta_fields=None):
        if not HAS_WEAVIATE:
            raise ImportError(
                "weaviate-client >= 4.0 is required for WeaviateVectorDBStorage. "
                "Install with: pip install weaviate-client"
            )
        super().__init__(
            namespace=namespace,
            workspace=workspace or "",
            global_config=global_config,
            embedding_func=embedding_func,
            meta_fields=meta_fields or set(),
        )
        self.__post_init__()

    def __post_init__(self):
        self._validate_embedding_func()

        kwargs = self.global_config.get("vector_db_storage_cls_kwargs", {})
        cosine_threshold = kwargs.get("cosine_better_than_threshold")
        if cosine_threshold is None:
            raise ValueError(
                "cosine_better_than_threshold must be specified in vector_db_storage_cls_kwargs"
            )
        self.cosine_better_than_threshold = cosine_threshold
        self._max_batch_size = self.global_config.get("embedding_batch_num", 32)

        # Collection naming: Lightrag_vdb_{namespace}_{model_suffix}
        suffix = self._generate_collection_suffix()
        base = f"Lightrag_vdb_{self.namespace}"
        self.collection_name = f"{base}_{suffix}" if suffix else base
        # Weaviate names: alphanumeric + underscore, must start with capital
        self.collection_name = self.collection_name.replace("-", "_").replace(".", "_")

        self.effective_workspace = self.workspace or "_default"
        self._client = None
        self._collection = None
        self._initialized = False

    def _to_uuid(self, id: str) -> str:
        """Convert string ID to deterministic UUID for Weaviate."""
        return str(uuid.uuid5(_WV_UUID_NS, f"{self.collection_name}_{id}"))

    async def initialize(self):
        if self._initialized:
            return

        url = os.environ.get("WEAVIATE_URL", "http://localhost:8080")
        api_key = os.environ.get("WEAVIATE_API_KEY")
        grpc_host = os.environ.get("WEAVIATE_GRPC_HOST")
        grpc_port = int(os.environ.get("WEAVIATE_GRPC_PORT", "50051"))

        parsed = urlparse(url)
        http_host = parsed.hostname or "localhost"
        http_port = parsed.port or 8080
        http_secure = parsed.scheme == "https"

        connect_kwargs = {
            "http_host": http_host,
            "http_port": http_port,
            "http_secure": http_secure,
            "grpc_secure": False,
        }
        if grpc_host:
            connect_kwargs["grpc_host"] = grpc_host
            connect_kwargs["grpc_port"] = grpc_port
        if api_key:
            connect_kwargs["auth_credentials"] = weaviate.auth.AuthApiKey(api_key)

        def _connect():
            client = weaviate.connect_to_custom(**connect_kwargs)

            if not client.collections.exists(self.collection_name):
                properties = [
                    Property(name="workspace_id", data_type=DataType.TEXT),
                    Property(name="original_id", data_type=DataType.TEXT),
                    Property(name="created_at", data_type=DataType.NUMBER),
                ]
                for mf in self.meta_fields:
                    if mf not in ("created_at",):
                        properties.append(Property(name=mf, data_type=DataType.TEXT))

                client.collections.create(
                    name=self.collection_name,
                    vectorizer_config=Configure.Vectorizer.none(),
                    properties=properties,
                )
            return client

        self._client = await asyncio.to_thread(_connect)
        self._collection = self._client.collections.get(self.collection_name)
        self._initialized = True
        logger.info("Weaviate initialized: collection=%s", self.collection_name)

    async def finalize(self):
        if self._client:
            def _close():
                self._client.close()
            await asyncio.to_thread(_close)
            self._client = None
            self._collection = None

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        if not data:
            return

        ids = list(data.keys())
        contents = [data[k].get("content", "") for k in ids]

        # Batch embed
        all_embeddings: list[list[float]] = []
        for i in range(0, len(contents), self._max_batch_size):
            batch = contents[i:i + self._max_batch_size]
            embs = await self.embedding_func(batch)
            all_embeddings.extend(embs)

        now = time.time()
        objects = []
        for idx, id_str in enumerate(ids):
            record = data[id_str]
            props: dict[str, Any] = {
                "workspace_id": self.effective_workspace,
                "original_id": id_str,
                "created_at": now,
            }
            for mf in self.meta_fields:
                if mf in record:
                    props[mf] = str(record[mf]) if record[mf] is not None else ""

            objects.append(DataObject(
                properties=props,
                vector=all_embeddings[idx],
                uuid=self._to_uuid(id_str),
            ))

        def _insert():
            self._collection.data.insert_many(objects)

        await asyncio.to_thread(_insert)

    async def query(self, query: str, top_k: int,
                    query_embedding: list[float] = None) -> list[dict[str, Any]]:
        if query_embedding is None:
            result = await self.embedding_func([query])
            query_embedding = result[0]

        def _search():
            return self._collection.query.near_vector(
                near_vector=query_embedding,
                limit=top_k,
                filters=Filter.by_property("workspace_id").equal(self.effective_workspace),
                return_metadata=MetadataQuery(distance=True),
                include_vector=False,
            ).objects

        objects = await asyncio.to_thread(_search)

        results = []
        for obj in objects:
            # Weaviate cosine distance: 0 = identical, 2 = opposite
            similarity = 1.0 - (obj.metadata.distance or 0.0)
            if similarity < self.cosine_better_than_threshold:
                continue

            entry: dict[str, Any] = {
                "id": obj.properties.get("original_id", str(obj.uuid)),
                "distance": similarity,
                "created_at": obj.properties.get("created_at", 0),
            }
            for mf in self.meta_fields:
                if mf in obj.properties:
                    entry[mf] = obj.properties[mf]
            results.append(entry)

        return results

    async def delete_entity(self, entity_name: str) -> None:
        def _delete():
            self._collection.data.delete_many(
                where=(
                    Filter.by_property("workspace_id").equal(self.effective_workspace)
                    & Filter.by_property("entity_name").equal(entity_name)
                )
            )

        await asyncio.to_thread(_delete)

    async def delete_entity_relation(self, entity_name: str) -> None:
        def _delete():
            self._collection.data.delete_many(
                where=(
                    Filter.by_property("workspace_id").equal(self.effective_workspace)
                    & (
                        Filter.by_property("src_id").equal(entity_name)
                        | Filter.by_property("tgt_id").equal(entity_name)
                    )
                )
            )

        await asyncio.to_thread(_delete)

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        wv_uuid = self._to_uuid(id)

        def _fetch():
            try:
                return self._collection.query.fetch_object_by_id(
                    uuid=wv_uuid, include_vector=True,
                )
            except Exception:
                return None

        obj = await asyncio.to_thread(_fetch)
        if obj is None:
            return None

        result: dict[str, Any] = {"id": id}
        for mf in self.meta_fields:
            if mf in obj.properties:
                result[mf] = obj.properties[mf]
        if obj.vector:
            result["vector"] = obj.vector
        return result

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        return [await self.get_by_id(id_str) for id_str in ids]

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        result: dict[str, list[float]] = {}
        for id_str in ids:
            data = await self.get_by_id(id_str)
            if data and "vector" in data:
                result[id_str] = data["vector"]
        return result

    async def delete(self, ids: list[str]) -> None:
        def _delete():
            for id_str in ids:
                try:
                    self._collection.data.delete_by_id(uuid=self._to_uuid(id_str))
                except Exception:
                    pass

        await asyncio.to_thread(_delete)

    async def index_done_callback(self) -> None:
        # Weaviate persists automatically
        pass

    async def drop(self) -> dict[str, str]:
        try:
            def _drop():
                self._collection.data.delete_many(
                    where=Filter.by_property("workspace_id").equal(
                        self.effective_workspace
                    )
                )

            await asyncio.to_thread(_drop)
            return {
                "status": "success",
                "message": f"Dropped data for workspace {self.effective_workspace}",
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
