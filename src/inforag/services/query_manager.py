"""Query operations for knowledgebases."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from inforag.services.kb_manager import KBInstance, KnowledgebaseManager

logger = logging.getLogger(__name__)

DEFAULT_MERGE_PROMPT = (
    "You are a research assistant synthesizing answers from multiple knowledge bases. "
    "Each knowledge base may contain different domains of information. "
    "Combine the individual answers into a single, coherent, comprehensive response. "
    "If answers conflict, note the discrepancy. "
    "If a knowledge base had no relevant information, you may ignore it. "
    "Do not mention the knowledge base names or IDs unless they add clarity."
)


class QueryManager:
    """Manages query operations for knowledgebases."""

    def __init__(self, mgr: KnowledgebaseManager) -> None:
        self._mgr = mgr

    async def _apply_metadata_filters(
        self, kb: KBInstance, filters: list[dict] | None,
    ) -> tuple[list[str] | None, dict]:
        """Resolve metadata filters to allowed doc IDs.

        Returns (allowed_ids_or_None, filter_metadata_dict).
        ``None`` means no restriction (no filters supplied).
        """
        if not filters:
            return None, {}
        allowed = await self._mgr.filter_documents_by_metadata(kb, filters)
        meta = {
            "metadata_filters_applied": len(filters),
            "matching_documents": len(allowed),
        }
        return allowed, meta

    @staticmethod
    def _inject_doc_id_constraint(
        kwargs: dict, allowed_doc_ids: list[str] | None,
    ) -> dict:
        """Add a constraint limiting LLM to specific doc IDs via user_prompt."""
        if allowed_doc_ids is None:
            return kwargs
        
        # Use user_prompt instead of system_prompt to avoid overwriting the 
        # LightRAG internal template (which uses system_prompt as a format string).
        # user_prompt is injected into the {user_prompt} placeholder in the template.
        existing = kwargs.get("user_prompt", "") or ""
        constraint = (
            "IMPORTANT: Only use information from documents with these IDs: "
            + ", ".join(allowed_doc_ids)
            + ". Ignore information from any other documents."
        )
        kwargs["user_prompt"] = (existing + "\n\n" + constraint).strip()
        return kwargs

    @staticmethod
    def _extract_rag_result(result: Any) -> tuple[str, list[dict]]:
        """Extract response and references from RAG result."""
        from lightrag.base import QueryResult
        if isinstance(result, QueryResult):
            return result.content or "", result.reference_list or []
        return str(result or ""), []

    async def query(
        self, kb: KBInstance, query_text: str, mode: str = "mix",
        metadata_filters: list[dict] | None = None, **kwargs,
    ) -> dict:
        await self._mgr._ensure_rag_initialized(kb)
        allowed_ids, filter_meta = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            return {"response": "No documents match the specified metadata filters.", "filter_metadata": filter_meta}

        # Migrate system_prompt to user_prompt to avoid overwriting LightRAG templates
        system_prompt = kwargs.pop("system_prompt", None)
        if system_prompt:
            existing = kwargs.get("user_prompt", "") or ""
            kwargs["user_prompt"] = (system_prompt + "\n\n" + existing).strip()

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        # Disable VLM enhanced for standard text queries (VLM has its own endpoint)
        kwargs.setdefault("vlm_enhanced", False)
        kwargs.setdefault("include_references", True)
        result = await kb.rag.aquery(query_text, mode=mode, **kwargs)
        response, references = self._extract_rag_result(result)
        return {
            "response": response,
            "references": references,
            "filter_metadata": filter_meta,
        }

    async def query_stream(
        self, kb: KBInstance, query_text: str, mode: str = "mix",
        metadata_filters: list[dict] | None = None, **kwargs,
    ):
        await self._mgr._ensure_rag_initialized(kb)
        allowed_ids, _ = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            yield "No documents match the specified metadata filters."
            return

        # Migrate system_prompt to user_prompt
        system_prompt = kwargs.pop("system_prompt", None)
        if system_prompt:
            existing = kwargs.get("user_prompt", "") or ""
            kwargs["user_prompt"] = (system_prompt + "\n\n" + existing).strip()

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        from lightrag.base import QueryParam
        param = QueryParam(mode=mode, stream=True, **kwargs)
        async for chunk in await kb.rag.lightrag.aquery(query_text, param=param):
            yield chunk

    async def query_context_only(
        self, kb: KBInstance, query_text: str, mode: str = "mix",
        metadata_filters: list[dict] | None = None, **kwargs,
    ) -> dict:
        await self._mgr._ensure_rag_initialized(kb)
        allowed_ids, filter_meta = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            return {"context": "", "filter_metadata": filter_meta}

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        from lightrag.base import QueryParam
        param = QueryParam(mode=mode, only_need_context=True, **kwargs)
        result = await kb.rag.lightrag.aquery(query_text, param=param)
        return {"context": result, "filter_metadata": filter_meta}

    async def query_multimodal(
        self, kb: KBInstance, query_text: str, multimodal_content: list[dict],
        mode: str = "mix", metadata_filters: list[dict] | None = None, **kwargs,
    ) -> dict:
        await self._mgr._ensure_rag_initialized(kb)
        allowed_ids, filter_meta = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            return {"response": "No documents match the specified metadata filters.", "filter_metadata": filter_meta}

        # Migrate system_prompt to user_prompt
        system_prompt = kwargs.pop("system_prompt", None)
        if system_prompt:
            existing = kwargs.get("user_prompt", "") or ""
            kwargs["user_prompt"] = (system_prompt + "\n\n" + existing).strip()

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        kwargs.setdefault("include_references", True)
        result = await kb.rag.aquery_with_multimodal(
            query_text, multimodal_content=multimodal_content, mode=mode, **kwargs,
        )
        response, references = self._extract_rag_result(result)
        return {
            "response": response,
            "references": references,
            "filter_metadata": filter_meta,
        }

    async def query_vlm(
        self, kb: KBInstance, query_text: str, mode: str = "mix",
        metadata_filters: list[dict] | None = None, **kwargs,
    ) -> dict:
        """Execute a VLM-enhanced query against a KB."""
        await self._mgr._ensure_rag_initialized(kb)
        allowed_ids, filter_meta = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            return {"response": "No documents match the specified metadata filters.", "filter_metadata": filter_meta}

        # Migrate system_prompt to user_prompt
        system_prompt = kwargs.pop("system_prompt", None)
        if system_prompt:
            existing = kwargs.get("user_prompt", "") or ""
            kwargs["user_prompt"] = (system_prompt + "\n\n" + existing).strip()

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        kwargs.setdefault("include_references", True)
        result = await kb.rag.aquery_vlm_enhanced(query_text, mode=mode, **kwargs)
        response, references = self._extract_rag_result(result)
        return {
            "response": response,
            "references": references,
            "filter_metadata": filter_meta,
        }

    # --- Multi-KB Query ---

    async def query_multi(
        self,
        kb_ids: list[str],
        query_text: str,
        mode: str = "mix",
        merge_prompt: Optional[str] = None,
        **kwargs,
    ) -> dict[str, Any]:
        kbs = [self._mgr.get_kb(kb_id) for kb_id in kb_ids]

        async def _query_one(kb: KBInstance) -> dict[str, Any]:
            try:
                result = await self.query(kb, query_text, mode=mode, **kwargs)
                return {"kb_id": kb.kb_id, "kb_name": kb.name, "response": result["response"]}
            except Exception as e:
                logger.warning("Multi-KB query failed for %s: %s", kb.kb_id, e)
                return {"kb_id": kb.kb_id, "kb_name": kb.name, "response": f"[Error: {e}]"}

        kb_results = await asyncio.gather(*[_query_one(kb) for kb in kbs])

        if len(kb_results) == 1:
            return {
                "response": kb_results[0]["response"],
                "kb_results": kb_results,
                "knowledgebases_queried": 1,
            }

        merge_input = self._build_merge_prompt(query_text, kb_results)
        system = merge_prompt or DEFAULT_MERGE_PROMPT
        llm_func = self._mgr._create_llm_func()
        merged = await llm_func(merge_input, system_prompt=system)

        return {
            "response": merged,
            "kb_results": kb_results,
            "knowledgebases_queried": len(kb_results),
        }

    @staticmethod
    def _build_merge_prompt(query: str, kb_results: list[dict]) -> str:
        parts = [f"Original question: {query}\n"]
        for i, r in enumerate(kb_results, 1):
            parts.append(f"--- Answer from '{r['kb_name']}' (KB {i}/{len(kb_results)}) ---")
            parts.append(r["response"])
            parts.append("")
        parts.append("Please synthesize a single unified answer from the above.")
        return "\n".join(parts)
