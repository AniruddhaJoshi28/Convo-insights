# Gap Analysis: InfoRAG vs Dify — Knowledge Base Document Management

## 1. Feature Comparison Matrix

| # | Feature Area | Dify | InfoRAG | Gap? |
|---|-------------|------|---------|------|
| **A** | **KB CRUD** | | | |
| A1 | Create KB | Yes | Yes | No |
| A2 | List KBs (paginated) | Yes | Yes | No |
| A3 | Get KB by ID | Yes | Yes | No |
| A4 | Update KB (name/desc) | Yes | Yes | No |
| A5 | Delete KB | Yes | Yes | No |
| A6 | KB permission model (only_me / all_team) | Yes | No | **GAP** |
| **B** | **Document Upload & Creation** | | | |
| B1 | Upload file | Yes | Yes | No |
| B2 | Create document from text | Yes | Yes | No |
| B3 | Batch/multi-file upload | Yes | Yes | No |
| B4 | Update document content by re-uploading file | Yes | No | **GAP** |
| B5 | Update document content by text replacement | Yes | No | **GAP** |
| **C** | **Document Listing & Search** | | | |
| C1 | List documents (paginated) | Yes | Yes | No |
| C2 | Search documents by name | Yes | Yes | No |
| C3 | Sort by multiple fields | No (basic) | Yes (8 fields) | InfoRAG ahead |
| C4 | Filter by enabled/disabled | No (API level) | Yes | InfoRAG ahead |
| C5 | Filter by status | Implicit | Yes | InfoRAG ahead |
| **D** | **Document Metadata** | | | |
| D1 | word_count | Yes | Yes | No |
| D2 | retrieval_count / hit_count | Yes | Yes | No |
| D3 | enabled toggle | Yes | Yes | No |
| D4 | tokens count (per doc) | Yes | No | **GAP** |
| D5 | Custom metadata fields (user-defined key/value) | Yes (v1.1+) | No | **GAP** |
| D6 | Built-in metadata (filename, uploader, upload date) | Yes | Partial (filename, created_at; no uploader) | **GAP** |
| D7 | Metadata-based retrieval filtering | Yes | No | **GAP** |
| D8 | Batch metadata assignment across documents | Yes | No | **GAP** |
| **E** | **Segment / Chunk Management** | | | |
| E1 | List chunks/segments of a document | Yes | No | **GAP** |
| E2 | Add chunk to document manually | Yes | No | **GAP** |
| E3 | Update individual chunk (content, keywords, answer) | Yes | No | **GAP** |
| E4 | Delete individual chunk | Yes | No | **GAP** |
| E5 | Enable/disable individual chunk | Yes | No | **GAP** |
| E6 | Chunk keywords | Yes | No | **GAP** |
| E7 | Chunk answer field (Q&A mode) | Yes | No | **GAP** |
| E8 | Child chunks (parent-child chunking) | Yes | No | **GAP** |
| **F** | **Indexing & Processing** | | | |
| F1 | Async document processing | Yes | Yes | No |
| F2 | Get indexing/embedding status per document | Yes (batch-level) | Yes (doc-level) | No |
| F3 | Indexing technique selection (high_quality / economy) | Yes | No | **GAP** |
| F4 | Process rules: separator, max_tokens, chunk_overlap | Yes | No (chunking delegated to RAG engine) | **GAP** |
| F5 | Pre-processing rules (remove extra spaces, URLs, emails) | Yes | No | **GAP** |
| **G** | **Chunking Modes** | | | |
| G1 | General mode (paragraph-based) | Yes | Yes | No |
| G2 | Parent-child mode | Yes | No | **GAP** |
| G3 | Q&A mode (question-answer pairs) | Yes | No | **GAP** |
| G4 | Custom separator configuration | Yes | No | **GAP** |
| G5 | Chunk overlap setting | Yes | No | **GAP** |
| G6 | Max chunk length setting | Yes | No | **GAP** |
| **H** | **Retrieval Settings** | | | |
| H1 | Vector search | Yes | Yes | No |
| H2 | Full-text / keyword search | Yes | Yes (via LightRAG modes) | No |
| H3 | Hybrid search (vector + keyword) | Yes | Yes (mix mode) | No |
| H4 | Reranking model support | Yes | No | **GAP** |
| H5 | Score threshold setting | Yes | No | **GAP** |
| H6 | TopK configuration | Yes | Yes | No |
| H7 | Semantic/keyword weight setting | Yes | No | **GAP** |
| H8 | Per-KB retrieval strategy configuration | Yes (stored) | No (per-query only) | **GAP** |
| **I** | **Bulk Operations** | | | |
| I1 | Bulk enable/disable documents | Yes (UI) | Yes (API) | No |
| I2 | Bulk delete documents | Yes (UI) | Yes (API) | No |
| I3 | Bulk metadata edit | Yes | No | **GAP** |
| **J** | **Stats & Analytics** | | | |
| J1 | KB-level stats (doc count, word count) | Yes | Yes | No |
| J2 | Per-doc retrieval/hit count | Yes | Yes | No |
| J3 | Enabled/disabled counts | No (UI only) | Yes | InfoRAG ahead |
| J4 | Per-status counts | No (UI only) | Yes | InfoRAG ahead |

---

## 2. Critical Gaps (High Priority)

These are features Dify has that would be expected by users building a document management UI.

### GAP-1: Segment/Chunk Management APIs (E1–E8)
**Impact: HIGH** — This is the biggest gap. Dify exposes full CRUD on individual chunks within a document. This lets users:
- View how their document was split
- Edit chunk content post-processing
- Add Q&A pairs or keywords to chunks
- Enable/disable specific chunks from retrieval
- Manage parent-child chunk hierarchies

**Recommendation:** Add chunk listing, create, update, delete, and enable/disable endpoints scoped to `/v1/knowledgebases/{kb_id}/documents/{doc_id}/chunks`.

### GAP-2: Custom Metadata System (D5, D7, D8)
**Impact: HIGH** — Dify v1.1+ allows users to define custom metadata fields on documents (e.g., department, author, category) with typed values, then filter retrieval results by metadata.

**Recommendation:** Add a metadata schema definition API at KB level and per-document metadata assignment. Support metadata filtering in query endpoints.

### GAP-3: Document Content Update (B4, B5)
**Impact: MEDIUM** — Dify allows re-uploading a file or replacing text content for an existing document, triggering re-indexing. InfoRAG only supports delete + re-upload.

**Recommendation:** Add `PUT /{kb_id}/documents/{doc_id}/update-by-file` and `PUT /{kb_id}/documents/{doc_id}/update-by-text` endpoints.

### GAP-4: Chunking Configuration (G4–G6, F4–F5)
**Impact: MEDIUM** — Dify lets users configure chunk separator, max chunk length, chunk overlap, and pre-processing rules (strip whitespace, remove URLs/emails). InfoRAG delegates this entirely to the RAG engine.

**Recommendation:** Expose chunking configuration per document or per KB. Store settings in DB and pass to RAG engine during processing.

### GAP-5: Retrieval Strategy Configuration (H4, H5, H7, H8)
**Impact: MEDIUM** — Dify stores per-KB retrieval settings (reranking model, score threshold, semantic/keyword weights). InfoRAG only accepts these per-query and has no reranking support.

**Recommendation:** Add per-KB retrieval settings (stored in DB), rerank model integration, and score threshold support.

---

## 3. Lower Priority Gaps

| Gap | Feature | Priority | Notes |
|-----|---------|----------|-------|
| GAP-6 | Token count per document (D4) | Low | Nice-to-have metric alongside word_count |
| GAP-7 | Uploader tracking (D6) | Low | Requires user/auth system |
| GAP-8 | KB permissions (A6) | Low | Requires multi-tenant/team features |
| GAP-9 | Indexing technique selection (F3) | Low | economy vs high_quality — depends on embedding strategy |
| GAP-10 | Q&A chunking mode (G3) | Low | Specialized; can be added with chunk management |
| GAP-11 | Parent-child chunking (G2) | Low | Advanced feature, even Dify's API has issues with it |

---

## 4. Where InfoRAG Is Ahead

| Feature | Details |
|---------|---------|
| **Advanced sorting** | 8 sortable fields vs Dify's basic listing |
| **Status/enabled filtering in API** | Dify does this mostly in UI, not exposed via API |
| **Aggregate stats endpoint** | KB-level stats with status and enabled/disabled breakdowns |
| **Multi-KB query** | Cross-KB query with LLM-based result merging — Dify doesn't have this |
| **Multimodal RAG** | Image/table/equation processing in queries |
| **VLM query** | Vision language model integration |
| **6 query modes** | local, global, hybrid, naive, mix, bypass |
| **Streaming queries** | NDJSON streaming responses |

---

## 5. Recommended Implementation Roadmap

| Phase | Features | Effort |
|-------|----------|--------|
| **Phase 1** | Chunk/segment CRUD APIs (GAP-1) | Large |
| **Phase 2** | Custom metadata system + metadata filtering (GAP-2) | Large |
| **Phase 3** | Document content update/re-index (GAP-3) | Medium |
| **Phase 4** | Chunking configuration (GAP-4) | Medium |
| **Phase 5** | Retrieval settings per KB + reranking (GAP-5) | Medium |
| **Phase 6** | Token counts, uploader tracking (GAP-6, GAP-7) | Small |
