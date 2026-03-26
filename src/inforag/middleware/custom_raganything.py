import asyncio
from functools import wraps
import json
import logging
import re
from typing import Dict, List, Any, Optional
from lightrag.utils import compute_mdhash_id
from lightrag.base import QueryParam, QueryResult
from raganything import RAGAnything
from raganything.utils import separate_content, insert_text_content, get_processor_for_type

logger = logging.getLogger(__name__)


class CustomRAGAnything(RAGAnything):
    """
    Customized RAGAnything that supports injecting custom metadata into chunks.

    Metadata is stored as a ``metadata`` field in each Qdrant chunk payload.
    Values are stored as **lists** to support multiple values extracted 
    across different document sections (e.g., multiple topics or dates).

    Usage
    -----
    Pass a plain ``metadata`` dict when calling ``insert_content_list``::

        await rag.insert_content_list(
            content_list=...,
            file_path=...,
            doc_id=...,
            metadata={"vendor": "Wipro", "contract_date": "2024-01-01"},
        )

    The dict is forwarded to LightRAG's ``ainsert`` as the ``metadatas``
    argument (one entry per document), so every chunk generated from that
    document inherits the metadata in its Qdrant payload.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Per-doc metadata map keyed by doc_id; used to inject metadata into
        # multimodal chunks that are built outside of lightrag.ainsert.
        self._doc_metadata_map: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # insert_content_list — the main entry point for document ingestion
    # ------------------------------------------------------------------

    async def insert_content_list(
        self,
        content_list: List[Dict[str, Any]],
        file_path: str = "unknown_document",
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        doc_id: str | None = None,
        display_stats: bool = None,
        metadata: Dict[str, Any] | None = None,  # Custom metadata field
        allowed_fields: List[str] | None = None, # List of user-defined field names
    ):
        print("Contentlist",content_list,"Metadata",metadata)
        """
        Overridden to support custom metadata injection into chunks.

        Parameters
        ----------
        metadata:
            Optional dict of key/value pairs to attach to every chunk.
            Values are aggregated into **lists** during extraction to support
            multi-value fields.
        """
        # Ensure LightRAG is initialized
        init_result = await self._ensure_lightrag_initialized()
        if isinstance(init_result, dict) and not init_result.get("success", False):
            raise RuntimeError(f"Failed to initialize LightRAG: {init_result.get('error', 'Unknown error')}")

        # Generate doc_id based on content if not provided
        if doc_id is None:
            doc_id = self._generate_content_based_doc_id(content_list)

        # List of placeholders to ignore if better values exist
        placeholders = {"string", "none", "null", "int", "float", "bool", "undefined", ""}
        
        # Pre-extract and aggregate metadata from all content blocks
        # Initial metadata values are also converted to lists
        
        # If allowed_fields is not provided, but metadata is, infer allowed_fields from metadata keys
        effective_allowed_fields: Optional[List[str]] = allowed_fields
        if effective_allowed_fields is None and metadata:
            if isinstance(metadata, dict):
                effective_allowed_fields = list(metadata.keys())
            elif isinstance(metadata, list):
                # Try to infer from list of dicts
                effective_allowed_fields = [m.get("field_name") for m in metadata if isinstance(m, dict) and m.get("field_name")]

        # Normalize incoming metadata to a flat dictionary
        normalized_metadata = {}
        if isinstance(metadata, dict):
            normalized_metadata = metadata
        elif isinstance(metadata, list):
            for item in metadata:
                if isinstance(item, dict) and "field_name" in item and "value" in item:
                    normalized_metadata[item["field_name"]] = item["value"]
        
        aggregated_metadata = {}
        if normalized_metadata:
            for k, v in normalized_metadata.items():
                if isinstance(effective_allowed_fields, list) and k not in effective_allowed_fields:
                    continue
                if isinstance(v, list):
                    aggregated_metadata[k] = set(v)
                else:
                    aggregated_metadata[k] = {v}
        
        # Track values in sets to handle duplicates across different chunks
        field_collections = aggregated_metadata
        
        # Aggregate content for metadata extraction
        aggregated_content_for_extraction = ""
        for item in content_list:
            # Aggregate from all possible content-bearing fields regardless of type
            fields = ["text", "content", "description", "table_body", "math_latex", "math_ascii"]
            for f in fields:
                val = item.get(f)
                if val:
                    aggregated_content_for_extraction += "\n" + str(val)

        if aggregated_content_for_extraction.strip():
            extracted = self._extract_metadata_from_content(aggregated_content_for_extraction)
            
            # Helper for case-insensitive matching
            allowed_map = {f.lower(): f for f in (effective_allowed_fields or [])}
            
            for key, val in extracted.items():
                target_key = key
                # Check for case-insensitive match if allowed_fields is active
                if effective_allowed_fields is not None:
                    if key.lower() in allowed_map:
                        target_key = allowed_map[key.lower()]
                    else:
                        continue # Skip if not in allowed fields
                
                if target_key not in field_collections:
                    field_collections[target_key] = set()
                field_collections[target_key].add(val)

        # NEW: LLM-based metadata extraction
        # Trigger if fields are specified OR if both metadata and allowed_fields are omitted (Discovery Mode)
        should_run_llm = (effective_allowed_fields is not None) or (not metadata and not allowed_fields)
        
        if should_run_llm:
            sample_text = ""
            total_items = len(content_list)
            indices_to_sample = []
            
            # 1. Distributed Sampling: Start, middle, and end of document
            if total_items <= 15:
                indices_to_sample = list(range(total_items))
            else:
                # Start: first 5
                indices_to_sample.extend(range(0, 5))
                # Middle: 5 items from center
                mid_start = max(5, (total_items // 2) - 2)
                mid_end = min(total_items - 5, mid_start + 5)
                indices_to_sample.extend(range(mid_start, mid_end))
                # End: last 5
                indices_to_sample.extend(range(max(mid_end, total_items - 5), total_items))
            
            # 2. Priority Sampling for Multimodal: Include items that look like they have metadata
            priority_indices = []
            for idx, item in enumerate(content_list):
                if idx in indices_to_sample: continue
                if item.get("type") in ("image", "table", "chart"):
                    # Quick check for metadata-like content in description
                    desc = str(item.get("description", ""))
                    if ":" in desc or "|" in desc:
                        priority_indices.append(idx)
                        if len(priority_indices) >= 5: break
            
            indices_to_sample.extend(priority_indices)
            
            # Remove duplicates and maintain order
            indices_to_sample = sorted(list(set(indices_to_sample)))
            
            for i in indices_to_sample:
                item = content_list[i]
                fields = ["text", "content", "description", "table_body", "math_latex", "math_ascii"]
                for f in fields:
                    val = item.get(f)
                    if val:
                        sample_text += str(val) + "\n"
                
                if len(sample_text) > 10000: # Slightly higher limit for robust sample
                    break
            
            if sample_text.strip():
                # Pass empty list for discovery if effective_allowed_fields is None
                llm_extracted = await self._extract_metadata_with_llm(sample_text, effective_allowed_fields or [])
                
                # Helper for case-insensitive matching
                allowed_map = {f.lower(): f for f in (allowed_fields or [])}
                
                for key, val in llm_extracted.items():
                    target_key = key
                    # Handle case-insensitive mapping
                    if allowed_fields is not None:
                        if key.lower() in allowed_map:
                            target_key = allowed_map[key.lower()]
                        else:
                            continue
                        
                    if target_key not in field_collections:
                        field_collections[target_key] = set()
                    
                    if isinstance(val, list):
                        for v in val:
                            if v and str(v).strip().lower() not in placeholders:
                                field_collections[target_key].add(v)
                    else:
                        if val and str(val).strip().lower() not in placeholders:
                            field_collections[target_key].add(val)

        # Deep Scan Fallback: If any allowed fields are still missing, scan the entire content list
        if effective_allowed_fields:
            missing_fields = [f for f in effective_allowed_fields if not field_collections.get(f)]
            if missing_fields:
                self.logger.info(f"Fields missing after primary extraction: {missing_fields}. Starting deep scan...")
                for item in content_list:
                    all_text = " ".join([str(item.get(f, "")) for f in ["text", "content", "description", "table_body"]])
                    if not any(mf in all_text for mf in missing_fields):
                        continue
                    
                    # Found a potential match, run targeted regex
                    potential_meta = self._extract_metadata_from_content(all_text)
                    for mf in missing_fields:
                        if mf in potential_meta:
                            if mf not in field_collections: field_collections[mf] = set()
                            field_collections[mf].add(potential_meta[mf])
                
                # Update missing list after regex
                missing_fields = [f for f in effective_allowed_fields if not field_collections.get(f)]
                if missing_fields:
                    self.logger.debug(f"Fields still missing after deep regex: {missing_fields}")

        # Convert aggregated fields into the final flat metadata dictionary
        final_flat_metadata = {}
        
        # Pre-populate allowed fields with None so they are explicitly displayed if missing
        if effective_allowed_fields:
            for field in effective_allowed_fields:
                final_flat_metadata[field] = None

        for key, values in field_collections.items():
            # Filter out placeholders/empty strings strictly
            filtered = {v for v in values if str(v).strip().lower() not in placeholders}
            
            if not filtered:
                # If everything was a placeholder, we keep it as None (if pre-populated) or skip
                continue
                
            # Formulate value: single value if one item, else list
            val_list = sorted(list(filtered), key=lambda x: str(x))
            val = val_list[0] if len(val_list) == 1 else val_list
            final_flat_metadata[key] = val
        
        print(f"Final Extracted Metadata for {doc_id}: {final_flat_metadata}")

        # Store the final aggregated metadata for this document
        if final_flat_metadata:
            self._doc_metadata_map[doc_id] = final_flat_metadata
        elif metadata:
            # Fallback for when no extraction happened, but we had manual metadata
            if isinstance(metadata, dict):
                fall_back_meta = {}
                for k, v in metadata.items():
                    if effective_allowed_fields is None or (isinstance(effective_allowed_fields, list) and k in effective_allowed_fields):
                        fall_back_meta[k] = v
                if fall_back_meta:
                    self._doc_metadata_map[doc_id] = fall_back_meta
            else:
                self._doc_metadata_map[doc_id] = metadata

        # Capture metadata for return before it potentially gets popped in finally
        extracted_metadata = self._doc_metadata_map.get(doc_id, {}).copy()

        # Use config defaults if not provided
        if display_stats is None:
            display_stats = self.config.display_content_stats

        self.logger.info(
            f"Starting customized content list insertion for: {file_path} ({len(content_list)} items)"
        )

        # Step 1: Separate text and multimodal content
        text_content, multimodal_items = separate_content(content_list)

        # Step 1.5: Set content source for context extraction (multimodal path)
        if hasattr(self, "set_content_source_for_context") and multimodal_items:
            self.set_content_source_for_context(content_list, self.config.content_format)

        # Define file_ref early so it's available for both text and multimodal paths
        file_ref = self._get_file_reference(file_path)

        # Step 2: Insert pure text content via LightRAG, attaching metadata.
        #
        # We pass the final aggregated metadata (stored in _doc_metadata_map)
        # to ensure every chunk gets the same comprehensive information.
        final_metadata = self._doc_metadata_map.get(doc_id, metadata)
        
        if text_content.strip():
            await self.insert_text_with_metadata(
                text=text_content,
                file_path=file_path,
                doc_id=doc_id,
                metadata=final_metadata,
                allowed_fields=allowed_fields,
                split_by_character=split_by_character,
                split_by_character_only=split_by_character_only,
            )

        # Step 3: Process multimodal content
        try:
            if multimodal_items:
                await self._process_multimodal_content(multimodal_items, file_ref, doc_id)
            else:
                await self._mark_multimodal_processing_complete(doc_id)
        finally:
            # Clean up the metadata map after processing completes.
            self._doc_metadata_map.pop(doc_id, None)

        self.logger.info(f"Customized content list insertion complete for: {file_path}")

        return extracted_metadata

    async def _ensure_lightrag_initialized(self):
        """
        Ensures LightRAG is initialized and applies metadata interception.
        """
        # Call base class to handle standard initialization
        result = await super()._ensure_lightrag_initialized()
        
        # If successfully initialized or already initialized, apply interception
        if self.lightrag and not getattr(self.lightrag.chunks_vdb, "_is_intercepted", False):
            self._setup_metadata_interceptor()
            
        return result

    def _setup_metadata_interceptor(self):
        """
        Dynamically intercepts LightRAG's chunk storage process to inject metadata.
        This ensures that when LightRAG saves chunks, we can inject our custom 
        metadata based on the document ID.
        """
        vdb = self.lightrag.chunks_vdb
        
        # Ensure 'metadata' is in the allowed fields for the vector DB
        if hasattr(vdb, "meta_fields"):
            vdb.meta_fields.add("metadata")
            
        original_upsert = vdb.upsert
        
        @wraps(original_upsert)
        async def intercepting_upsert(data: Dict[str, Any]):
            # 'data' is a dict mapping chunk_id to chunk_info
            for chunk_id, chunk_info in data.items():
                doc_id = chunk_info.get("full_doc_id")
                # If we have stored metadata for this doc, inject it into the chunk
                if doc_id and doc_id in self._doc_metadata_map:
                    chunk_info["metadata"] = self._doc_metadata_map[doc_id]
            
            return await original_upsert(data)
            
        vdb.upsert = intercepting_upsert
        vdb._is_intercepted = True
        self.logger.info("Metadata interception active for vector storage")

    async def insert_text_with_metadata(
        self,
        text: str,
        file_path: str = "unknown_document",
        doc_id: str | None = None,
        metadata: Dict[str, Any] | None = None,
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        allowed_fields: List[str] | None = None,
    ):
        """
        Wrapper to insert raw text with metadata.
        
        Populates _doc_metadata_map so the intersection logic can pick it up
        when LightRAG processes the text.
        """
        # Ensure LightRAG is initialized and patched
        await self._ensure_lightrag_initialized()

        if not doc_id:
            doc_id = compute_mdhash_id(text, prefix="doc-")

        file_ref = self._get_file_reference(file_path)
        
        # Normalize metadata to flat dict
        final_meta = {}
        if isinstance(metadata, dict):
            active_meta = metadata
        elif isinstance(metadata, list):
            active_meta = {}
            for item in metadata:
                if isinstance(item, dict) and "field_name" in item and "value" in item:
                    active_meta[item["field_name"]] = item["value"]
        else:
            active_meta = {}

        if active_meta:
            effective_allowed_fields = allowed_fields
            if effective_allowed_fields is None:
                effective_allowed_fields = list(active_meta.keys())
                
            for k, v in active_meta.items():
                if isinstance(effective_allowed_fields, list) and k in effective_allowed_fields:
                    final_meta[k] = v
            if not final_meta:
                final_meta = None
        else:
            final_meta = None

        # Store in map for interception
        if final_meta:
            self._doc_metadata_map[doc_id] = final_meta

        self.logger.info(f"Inserting text with metadata for: {file_path} (doc_id: {doc_id})")

        try:
            await insert_text_content(
                self.lightrag,
                input=text,
                file_paths=file_ref,
                split_by_character=split_by_character,
                split_by_character_only=split_by_character_only,
                ids=doc_id,
            )
        finally:
            # Clean up after individual text insertion if it wasn't part of insert_content_list
            # (In insert_content_list, the cleanup happens in its own finally block)
            pass

        return final_meta

    # ------------------------------------------------------------------
    # Metadata Extraction Helper
    # ------------------------------------------------------------------

    def _extract_metadata_from_content(self, content: str) -> Dict[str, Any]:
        """
        Extract key-value pairs from markdown-like content (e.g., tables or labeled lines).
        Example: '| Author | Aniruddha Joshi |' -> {'Author': 'Aniruddha Joshi'}
        """
        extracted = {}
        
        # Pattern 1: Markdown Table rows with exactly two columns (Field | Value)
        # matches: | Author | Aniruddha Joshi |
        table_rows = re.findall(r'\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|', content)
        for field, value in table_rows:
            field = field.strip()
            value = value.strip()
            
            # Stricter filtering for keys to avoid noise (currency, numbers, separators)
            if not self._is_valid_metadata_key(field):
                continue
                
            # Skip empty or placeholder values
            if not value or value.lower() in ("n/a", "none"):
                continue
                
            extracted[field] = value

        # Pattern 2: Labeled lines (e.g., "Author: Aniruddha Joshi")
        # only if not already found in table
        labels = re.findall(r'^([^:\n]{3,25}):\s*(.+)$', content, re.MULTILINE)
        for field, value in labels:
            field = field.strip()
            val_text = value.strip()
            
            if field not in extracted:
                if self._is_valid_metadata_key(field) and val_text:
                    extracted[field] = val_text

        # Pattern 3: Space-separated labels (e.g., "topic    finance")
        # Requires at least 2 or 3 spaces to distinguish from normal text
        space_labels = re.findall(r'^([^:\n\s]{3,25})\s{3,}(.+)$', content, re.MULTILINE)
        for field, value in space_labels:
            field = field.strip()
            val_text = value.strip()
            
            if field not in extracted:
                if self._is_valid_metadata_key(field) and val_text:
                    # Avoid catching whole sentences
                    if len(val_text.split()) <= 10:
                        extracted[field] = val_text
                
        return extracted

    async def _extract_metadata_with_llm(
        self, text: str, allowed_fields: List[str] = None
    ) -> Dict[str, Any]:
        """
        Extract metadata from text using the LLM. 
        Supports discovery mode if allowed_fields is empty.
        """

        prompt = (
            "You are a metadata extraction expert. Identify ALL metadata fields (key-value pairs) "
            "present in the following text sample.\n\n"
            "DETECTION RULE: The text contains tables and labeled lines. "
            "Identify fields even if they are case-insensitive matches or conceptual matches.\n\n"
            f"Target Fields to prioritize: {', '.join(allowed_fields) if allowed_fields else 'source, page, topic, section, chunk_type'}\n\n"
            "Rules:\n"
            "1. Extract values EXACTLY as they appear in the text.\n"
            "2. Identify ALL fields present in the table or text.\n"
            "3. MATCHING: If you see a field that looks like one of the Target Fields (e.g., 'Gross Profit' matches 'Gross profit'), extract it using the Target Field name.\n"
            "4. If a field has multiple unique values, return them as a list.\n"
            "5. Return results as a clean, single-level JSON dictionary.\n"
            "6. If no metadata is found, return {}.\n\n"
            f"Text Sample:\n{text}"
        )

        try:
            # Fix: Handle the 'hashing_kv' KeyError by ensuring we pass it if calling directly,
            # but ideally we use the partially applied version from LightRAG.
            if self.lightrag and hasattr(self.lightrag, "llm_model_func"):
                # The wrapped func expects prompt as first arg.
                # If it still fails with hashing_kv error, it means the wrapper is missing it.
                try:
                    response = await self.lightrag.llm_model_func(prompt)
                except KeyError as ke:
                    if "hashing_kv" in str(ke):
                        # Emergency fallback: provide hashing_kv from lightrag directly
                        self.logger.debug("llm_model_func missing hashing_kv, providing manually")
                        response = await self.lightrag.llm_model_func(
                            prompt, 
                            hashing_kv=self.lightrag.hashing_kv
                        )
                    else:
                        raise
            else:
                # Fallback to base llm_model_func (signature: prompt, **kwargs)
                response = await self.llm_model_func(prompt)
            
            # Handle potential dictionary response (some model funcs return { "content": "..." })
            if isinstance(response, dict):
                response = response.get("content", str(response))
            elif not isinstance(response, str):
                response = str(response)
            
            # Clean up response if it contains markdown markers
            clean_response = response.strip()
            if clean_response.startswith("```json"):
                clean_response = clean_response[7:]
                if clean_response.endswith("```"):
                    clean_response = clean_response[:-3]
            elif clean_response.startswith("```"):
                clean_response = clean_response[3:]
                if clean_response.endswith("```"):
                    clean_response = clean_response[:-3]
            
            # Additional cleanup for hidden characters
            clean_response = clean_response.strip()
            
            return json.loads(clean_response)
        except Exception as e:
            self.logger.warning(f"LLM metadata extraction failed or returned invalid JSON: {e}")
            self.logger.debug(f"Raw response: {response if 'response' in locals() else 'N/A'}")
            return {}

    def _is_valid_metadata_key(self, key: str) -> bool:
        """
        Simplified helper to filter out only truly unnecessary fields like 
        separators and technical garbage.
        """
        if not key or not key.strip():
            return False
            
        # Ignore common technical separators like "---", "===", "___"
        # These are clearly not metadata fields.
        if re.match(r'^[-=_.*]+$', key):
            return False
            
        # Ignore extremely long keys which are likely content chunks, not labels.
        if len(key) > 80:
            return False
            
        return True

    # ------------------------------------------------------------------
    # _convert_to_lightrag_chunks_type_aware — multimodal chunk builder
    # ------------------------------------------------------------------

    def _convert_to_lightrag_chunks_type_aware(
        self, multimodal_data_list: List[Dict[str, Any]], file_path: str, doc_id: str
    ) -> Dict[str, Any]:
        """
        Overridden to inject custom metadata into multimodal chunks.

        Metadata is stored under the ``"metadata"`` key in the chunk dict,
        which Qdrant will store as a top-level payload field (LightRAG's
        ``chunks_vdb.meta_fields`` already includes ``"metadata"``).
        """
        chunks = {}
        # Retrieve metadata stored during insert_content_list for this doc.
        extra_metadata = self._doc_metadata_map.get(doc_id, {})

        for data in multimodal_data_list:
            description = data["description"]
            entity_info = data["entity_info"]
            chunk_order_index = data["chunk_order_index"]
            content_type = data["content_type"]
            original_item = data["original_item"]

            # Apply the appropriate chunk template based on content type
            formatted_chunk_content = self._apply_chunk_template(
                content_type, original_item, description
            )

            # Generate chunk_id
            chunk_id = compute_mdhash_id(formatted_chunk_content, prefix="chunk-")

            # Calculate tokens
            tokens = len(self.lightrag.tokenizer.encode(formatted_chunk_content))

            # Use full path or basename based on config
            file_ref = self._get_file_reference(file_path)

            # Build LightRAG standard chunk format
            chunk_data = {
                "content": formatted_chunk_content,
                "tokens": tokens,
                "full_doc_id": doc_id,
                "chunk_order_index": chunk_order_index,
                "file_path": file_ref,
                "llm_cache_list": [],
                # Multimodal-specific metadata
                "is_multimodal": True,
                "modal_entity_name": entity_info["entity_name"],
                "original_type": data["content_type"],
                "page_idx": data["item_info"].get("page_idx", 0),
            }

            # Inject custom metadata under the standard "metadata" key.
            # We use the pre-aggregated document-level metadata for consistency.
            if extra_metadata:
                chunk_data["metadata"] = extra_metadata

            chunks[chunk_id] = chunk_data

        self.logger.debug(
            f"Converted {len(chunks)} multimodal items to augmented multimodal chunks format"
        )
        return chunks

    async def _handle_rag_query(self, query: str, mode: str, system_prompt: str | None, **kwargs) -> str | QueryResult:
        """Helper to handle RAG query with optional reference extraction."""
        # Map history_messages to conversation_history for LightRAG
        if "history_messages" in kwargs and "conversation_history" not in kwargs:
            kwargs["conversation_history"] = kwargs.pop("history_messages")
        
        include_references = kwargs.get("include_references", False)
        
        # If references are requested, we use aquery_llm to get structured data
        if include_references:
            # Create query parameters
            query_param = QueryParam(mode=mode, **kwargs)
            
            self.logger.info(f"Executing query with references: {query[:100]}...")
            # Call LightRAG's structured data method
            result_dict = await self.lightrag.aquery_llm(
                query, param=query_param, system_prompt=system_prompt
            )
            # Create a QueryResult object to return both content and raw data (references)
            return QueryResult(
                content=result_dict.get("llm_response", {}).get("content"),
                raw_data=result_dict.get("raw_data")
            )
        
        # Fallback to standard string result via LightRAG's aquery
        query_param = QueryParam(mode=mode, **kwargs)
        return await self.lightrag.aquery(
            query, param=query_param, system_prompt=system_prompt
        )

    async def aquery(self, query: str, mode: str = "mix", system_prompt: str | None = None, **kwargs) -> str | QueryResult:
        """
        Overridden to handle 'history_messages' mapping and structured data retrieval.
        """
        # Extract vlm_enhanced before passing kwargs to QueryParam
        vlm_enhanced = kwargs.pop("vlm_enhanced", False)
        if vlm_enhanced and hasattr(self, "vision_model_func") and self.vision_model_func:
            return await self.aquery_vlm_enhanced(query, mode=mode, system_prompt=system_prompt, **kwargs)
            
        return await self._handle_rag_query(query, mode=mode, system_prompt=system_prompt, **kwargs)

    async def aquery_vlm_enhanced(
        self, query: str, mode: str = "mix", system_prompt: str | None = None, **kwargs
    ) -> str | QueryResult:
        """
        Overridden to handle 'history_messages' mapping and structured data retrieval for VLM.
        """
        # Map history_messages to conversation_history
        if "history_messages" in kwargs and "conversation_history" not in kwargs:
            kwargs["conversation_history"] = kwargs.pop("history_messages")

        # If references are requested, we need a special path because RAGAnything's 
        # aquery_vlm_enhanced returns a string.
        include_references = kwargs.get("include_references", False)
        if include_references:
            # We must process vision context first, then call aquery_data/llm
            enhanced_query = await self._process_multimodal_query_content(query, []) # VLM enhanced uses vision_func for context
            # Wait, VLM enhanced usually uses vision_func to describe images.
            # RAGAnything's aquery_vlm_enhanced calls vision_func and then aquery.
            
            # Let's just use the base implementation's logic but call our _handle_rag_query
            # actually RAGAnything.aquery_vlm_enhanced is hardcoded to call lightrag.aquery.
            
            # Re-implementing simplified aquery_vlm_enhanced logic with reference support:
            vision_context = await self.vision_model_func(query, **kwargs)
            enhanced_query = f"{query}\n\nVision Context:\n{vision_context}"
            return await self._handle_rag_query(enhanced_query, mode=mode, system_prompt=system_prompt, **kwargs)

        return await super().aquery_vlm_enhanced(query, mode=mode, system_prompt=system_prompt, **kwargs)