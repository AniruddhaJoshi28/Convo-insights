"""Elasticsearch vector storage adapter for LightRAG.

Implements BaseVectorStorage using the elasticsearch-py async client.
Registered as an external adapter — no LightRAG source modifications needed.

Env vars:
    ELASTICSEARCH_URL: Endpoint URL (default: http://localhost:9200)
    ELASTICSEARCH_API_KEY: API key authentication (optional)
    ELASTICSEARCH_USERNAME: Basic auth username (optional)
    ELASTICSEARCH_PASSWORD: Basic auth password (optional)
    ELASTICSEARCH_CLOUD_ID: Elastic Cloud deployment ID (optional)

Install: pip install elasticsearch[async]>=8.0.0
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any

from lightrag.base import BaseVectorStorage

logger = logging.getLogger(__name__)

try:
    from elasticsearch import AsyncElasticsearch
    from elasticsearch.helpers import async_bulk

    HAS_ELASTICSEARCH = True
except ImportError:
    HAS_ELASTICSEARCH = False


@dataclass
class ElasticVectorDBStorage(BaseVectorStorage):
    """Elasticsearch vector storage backend for LightRAG."""

    def __init__(self, namespace, global_config, embedding_func,
                 workspace=None, meta_fields=None):
        if not HAS_ELASTICSEARCH:
            raise ImportError(
                "elasticsearch[async] >= 8.0 is required for ElasticVectorDBStorage. "
                "Install with: pip install elasticsearch[async]"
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

        # Index naming: lightrag_vdb_{namespace}_{model_suffix}
        suffix = self._generate_collection_suffix()
        base = f"lightrag_vdb_{self.namespace}"
        self.index_name = f"{base}_{suffix}" if suffix else base
        # ES index names: lowercase, no special chars except hyphen/underscore
        self.index_name = self.index_name.lower().replace(".", "_").replace("/", "_")

        self.effective_workspace = self.workspace or "_default"
        self._client: AsyncElasticsearch | None = None
        self._initialized = False

    async def initialize(self):
        if self._initialized:
            return

        url = os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200")
        api_key = os.environ.get("ELASTICSEARCH_API_KEY")
        username = os.environ.get("ELASTICSEARCH_USERNAME")
        password = os.environ.get("ELASTICSEARCH_PASSWORD")
        cloud_id = os.environ.get("ELASTICSEARCH_CLOUD_ID")

        client_kwargs: dict[str, Any] = {}
        if cloud_id:
            client_kwargs["cloud_id"] = cloud_id
        else:
            client_kwargs["hosts"] = [url]

        if api_key:
            client_kwargs["api_key"] = api_key
        elif username and password:
            client_kwargs["basic_auth"] = (username, password)

        self._client = AsyncElasticsearch(**client_kwargs)

        # Create index with vector mapping if not exists
        exists = await self._client.indices.exists(index=self.index_name)
        if not exists:
            mappings: dict[str, Any] = {
                "vector": {
                    "type": "dense_vector",
                    "dims": self.embedding_func.embedding_dim,
                    "index": True,
                    "similarity": "cosine",
                },
                "workspace_id": {"type": "keyword"},
                "original_id": {"type": "keyword"},
                "created_at": {"type": "double"},
            }
            for mf in self.meta_fields:
                if mf not in mappings:
                    mappings[mf] = {"type": "text", "fields": {"keyword": {"type": "keyword"}}}

            await self._client.indices.create(
                index=self.index_name,
                body={"mappings": {"properties": mappings}},
            )

        self._initialized = True
        logger.info("Elasticsearch initialized: index=%s", self.index_name)

    async def finalize(self):
        if self._client:
            await self._client.close()
            self._client = None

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
        actions = []
        for idx, id_str in enumerate(ids):
            record = data[id_str]
            doc: dict[str, Any] = {
                "vector": all_embeddings[idx],
                "workspace_id": self.effective_workspace,
                "original_id": id_str,
                "created_at": now,
            }
            for mf in self.meta_fields:
                if mf in record:
                    doc[mf] = str(record[mf]) if record[mf] is not None else ""

            actions.append({
                "_index": self.index_name,
                "_id": id_str,
                "_source": doc,
            })

        await async_bulk(self._client, actions, refresh="false")

    async def query(self, query: str, top_k: int,
                    query_embedding: list[float] = None) -> list[dict[str, Any]]:
        if query_embedding is None:
            result = await self.embedding_func([query])
            query_embedding = result[0]

        body: dict[str, Any] = {
            "knn": {
                "field": "vector",
                "query_vector": query_embedding,
                "k": top_k,
                "num_candidates": max(top_k * 2, 50),
                "filter": {"term": {"workspace_id": self.effective_workspace}},
            },
            "_source": True,
            "size": top_k,
        }

        response = await self._client.search(index=self.index_name, body=body)
        hits = response.get("hits", {}).get("hits", [])

        results = []
        for hit in hits:
            # ES cosine similarity score: (1 + cos_sim) / 2, mapped to [0, 1]
            raw_score = hit.get("_score", 0.0)
            similarity = 2.0 * raw_score - 1.0
            if similarity < self.cosine_better_than_threshold:
                continue

            source = hit.get("_source", {})
            entry: dict[str, Any] = {
                "id": source.get("original_id", hit["_id"]),
                "distance": similarity,
                "created_at": source.get("created_at", 0),
            }
            for mf in self.meta_fields:
                if mf in source:
                    entry[mf] = source[mf]
            results.append(entry)

        return results

    async def delete_entity(self, entity_name: str) -> None:
        await self._client.delete_by_query(
            index=self.index_name,
            body={
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"workspace_id": self.effective_workspace}},
                            {"term": {"entity_name.keyword": entity_name}},
                        ]
                    }
                }
            },
            refresh="false",
        )

    async def delete_entity_relation(self, entity_name: str) -> None:
        await self._client.delete_by_query(
            index=self.index_name,
            body={
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"workspace_id": self.effective_workspace}},
                        ],
                        "should": [
                            {"term": {"src_id.keyword": entity_name}},
                            {"term": {"tgt_id.keyword": entity_name}},
                        ],
                        "minimum_should_match": 1,
                    }
                }
            },
            refresh="false",
        )

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        try:
            doc = await self._client.get(index=self.index_name, id=id)
            source = doc["_source"]
            result: dict[str, Any] = {"id": id}
            for mf in self.meta_fields:
                if mf in source:
                    result[mf] = source[mf]
            if "vector" in source:
                result["vector"] = source["vector"]
            return result
        except Exception:
            return None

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
        for id_str in ids:
            try:
                await self._client.delete(index=self.index_name, id=id_str)
            except Exception:
                pass

    async def index_done_callback(self) -> None:
        # Refresh index to make changes searchable
        if self._client:
            await self._client.indices.refresh(index=self.index_name)

    async def drop(self) -> dict[str, str]:
        try:
            await self._client.delete_by_query(
                index=self.index_name,
                body={
                    "query": {
                        "term": {"workspace_id": self.effective_workspace}
                    }
                },
                refresh="true",
            )
            return {
                "status": "success",
                "message": f"Dropped data for workspace {self.effective_workspace}",
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
