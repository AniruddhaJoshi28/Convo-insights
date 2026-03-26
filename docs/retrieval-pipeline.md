# InfoRAG Retrieval Pipeline — Technical Deep Dive

## Executive Summary

InfoRAG processes documents through three distinct layers: **parsing** (CPU-only content extraction), **ingestion** (AI-powered knowledge graph construction), and **retrieval** (multi-signal search + LLM answer generation). Understanding these layers is critical because different AI models are used at different stages — and some stages use no AI at all.

This architecture delivers accuracy through **multi-signal retrieval** (graph + vector + multimodal) and consistency through **per-KB isolation**, **metadata filtering**, and **deterministic caching**.

---

## 1. Three-Layer Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│  LAYER 1: PARSING  (HybridParser, VLM, or Auto-VLM extraction)          │
│                                                                         │
│  Document file → Parser → list[dict] content blocks                     │
│                                                                         │
│  PPStructureV3: PDF/images → text, tables, equations, image paths       │
│  Docling:       Office/HTML → text, tables                              │
│  SimpleParser:  PDF/Office  → text, tables (lightweight)                │
│  VLM Parser:    PDF/images  → vision model extraction → text, tables    │
│  Auto-VLM:     PDF → per-page routing (pdfplumber or VLM) → text, tbls │
│  Direct read:   .txt/.md    → raw text (no parser needed)               │
│                                                                         │
│  Output: [{"type":"text","content":"..."}, {"type":"table","content":"..│
│           {"type":"image","img_path":"..."}, {"type":"equation",...}]    │
│                                                                         │
│  *** VLM parser uses vision model; all others are pure file extraction  │
└─────────────────────────────────────────────────────────────────────────┘
                              │
                    content_list (list[dict])
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  LAYER 2: INGESTION  (RAGAnything → LightRAG)                          │
│                                                                         │
│  separate_content(content_list) splits into:                            │
│                                                                         │
│  ┌─── Text blocks ──────────────────────────────────────────────────┐  │
│  │  LightRAG ainsert():                                              │  │
│  │    1. Chunk text (1200 tokens, 100 overlap)                       │  │
│  │    2. LLM extracts entities + relationships per chunk             │  │
│  │    3. LLM gleaning pass (correction)                              │  │
│  │    4. LLM summarizes merged entity descriptions                   │  │
│  │    5. Store: chunks→VectorDB, entities→Graph+VectorDB             │  │
│  │                                                                    │  │
│  │  Uses: TEXT LLM only (e.g., GPT-4o-mini)                         │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                                                         │
│  ┌─── Multimodal items ─────────────────────────────────────────────┐  │
│  │  RAGAnything _process_multimodal_content():                       │  │
│  │                                                                    │  │
│  │  Images:    img_path → base64 encode → VISION MODEL → description │  │
│  │  Tables:    table_body → TEXT LLM → analysis/summary              │  │
│  │  Equations: latex → TEXT LLM → plain-text description             │  │
│  │                                                                    │  │
│  │  Each item → text chunk + entity node in knowledge graph          │  │
│  │                                                                    │  │
│  │  Uses: VISION MODEL for images only, TEXT LLM for tables/equations│  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
                              │
              Vector DB + Graph Store + KV Store populated
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  LAYER 3: RETRIEVAL  (LightRAG query + optional VLM)                   │
│                                                                         │
│  /query         → KG search + vector search → TEXT LLM → answer        │
│  /query/stream  → same as above, streaming                              │
│  /query/context → KG search + vector search → raw context (no LLM)     │
│  /query/vlm     → KG search + vector search → finds image paths in     │
│                    context → encodes images → VISION MODEL → answer     │
│                                                                         │
│  Uses: TEXT LLM for standard queries, VISION MODEL only for /query/vlm │
└─────────────────────────────────────────────────────────────────────────┘
```

### Where Each AI Model Is Used

| Stage | Component | Text LLM | Vision Model (VLM) |
|-------|-----------|----------|-------------------|
| **Layer 1: Parsing (text/external-ocr)** | HybridParser | No | No |
| **Layer 1: Parsing (vlm mode)** | VLM extraction | No | **Yes** (text extraction from page images) |
| **Layer 1: Parsing (auto-vlm mode)** | Per-page routing | No | **Yes** (image pages only) |
| **Layer 2: Ingestion — text** | LightRAG chunking + entity extraction | Yes (extraction, gleaning, summarization) | No |
| **Layer 2: Ingestion — images** | ImageModalProcessor | No | **Yes** (image → description) |
| **Layer 2: Ingestion — tables** | TableModalProcessor | Yes (table analysis) | No |
| **Layer 2: Ingestion — equations** | EquationModalProcessor | Yes (formula description) | No |
| **Layer 3: Query — standard** | LightRAG aquery() | Yes (keyword extraction + answer generation) | No |
| **Layer 3: Query — VLM** | RAGAnything aquery_vlm_enhanced() | Yes (keyword extraction) | **Yes** (answer with images) |

---

## 2. Layer 1: Parsing (HybridParser)

The parsing layer converts document files into structured content blocks. In `text`/`external-ocr` modes, HybridParser does **pure content extraction** with no AI involved. In `vlm` mode, a vision-language model extracts text from all page images. In `auto-vlm` mode, pages are analyzed individually — text-only pages use pdfplumber while image-containing pages use the vision model.

**Backward-compatible aliases:** `simple` → `text`, `advanced` → `external-ocr`, `hybrid` → `external-ocr`, `auto` → `text`

### Parser Routing (text mode)

| File Types | Parser | Engine | AI Used? |
|------------|--------|--------|----------|
| `.txt`, `.md`, `.csv` | Direct read | Python file I/O | No — **fast path, bypasses all parsers** |
| `.pdf` | SimpleParser | pdfplumber (text + tables) | No |
| Office (`.docx`, `.pptx`, `.xlsx`) | SimpleParser | python-docx/pptx/openpyxl | No |
| Images, `.doc`, `.html` | Not supported | Error with install hint | N/A |

### Parser Routing (external-ocr mode)

| File Types | Parser | Engine | AI Used? |
|------------|--------|--------|----------|
| `.txt`, `.md`, `.csv` | Direct read | Python file I/O | No — **fast path, bypasses all parsers** |
| `.pdf` | PPStructureV3Parser | PaddleOCR PP-StructureV3 | No LLM/VLM — specialized CV models for layout detection and OCR |
| Images (`.png`, `.jpg`, etc.) | PPStructureV3Parser | PaddleOCR PP-StructureV3 | No LLM/VLM — CV-based text extraction |
| Office (`.docx`, `.pptx`, `.xlsx`) | DoclingParser | Docling | No LLM/VLM — rule-based document parsing |
| HTML (`.html`, `.htm`) | DoclingParser | Docling | No LLM/VLM — HTML structure parsing |

**Important distinction**: PaddleOCR uses specialized computer vision models for layout detection (20 categories), table structure recognition, and OCR text extraction. These are **not** LLMs or VLMs — they are small, fast, task-specific CV models that run on CPU.

### Parser Routing (vlm mode)

| File Types | Method | AI Used? |
|------------|--------|----------|
| `.txt`, `.md`, `.csv` | Direct read | No — same fast path |
| `.pdf` | PyMuPDF renders pages → vision model extracts text/tables | **Yes** — VLM per page |
| Images (`.png`, `.jpg`, `.bmp`, `.tiff`) | Direct → vision model extracts text/tables | **Yes** — VLM per image |
| Office (`.docx`, `.pptx`, `.xlsx`) | Falls back to text parser | No |
| `.doc`, `.html`, etc. | Not supported — error with install hint | N/A |

### Parser Routing (auto-vlm mode)

| File Types | Method | AI Used? |
|------------|--------|----------|
| `.txt`, `.md`, `.csv` | Direct read | No — same fast path |
| `.pdf` | Per-page: text-only pages → pdfplumber; image pages → VLM | **Selective** — VLM only for image pages |
| Images (`.png`, `.jpg`, `.bmp`, `.tiff`) | Direct → vision model extracts text/tables | **Yes** — VLM per image |
| Office (`.docx`, `.pptx`, `.xlsx`) | Falls back to text parser | No |
| `.doc`, `.html`, etc. | Not supported — error with install hint | N/A |

**Auto-VLM detection sub-modes** (controlled by `AUTO_VLM_DETECTION` env var):

| Sub-mode | Detection Method | Catches |
|----------|-----------------|---------|
| `embedded` (default) | pdfplumber `page.images` | Embedded raster images (photos, scanned figures) |
| `render` | PyMuPDF `get_images()` + `get_drawings()` | Raster images + vector charts/diagrams |

**Auto-VLM processing flow for PDFs:**
1. Open PDF and analyze each page for images (using detection sub-mode)
2. Text-only pages → pdfplumber text + table extraction (fast, no API calls)
3. Image pages → PyMuPDF renders to PNG → vision model extracts text/tables
4. Merge all content blocks sorted by page index
5. Insert via RAGAnything's content pipeline

**VLM extraction flow**: Each page image is sent to the configured vision model (e.g., GPT-4o) with an extraction prompt that returns structured JSON containing `text_content` and `tables`. These are converted to standard `type: "text"` and `type: "table"` content blocks, which then flow through LightRAG's full entity extraction pipeline — preserving proper knowledge graph construction.

**Why not pass pages as images to RAGAnything?** RAGAnything's `ImageModalProcessor` generates visual *descriptions* and creates a single entity per image. LightRAG's entity/relationship extraction pipeline never runs on that text. A 20-page clinical PDF would produce 20 generic "Page N (image)" entities instead of proper domain-specific entities with relationships. The VLM parser avoids this by extracting text that feeds into the standard text pipeline.

### Parser Output Format

All parsers produce the same unified format:

```python
[
    {"type": "text",     "text": "paragraph content",         "page_idx": 0},
    {"type": "table",    "table_body": "| col1 | col2 |\n...", "page_idx": 1},
    {"type": "image",    "img_path": "/absolute/path/img.jpg", "page_idx": 2},
    {"type": "equation", "latex": "E = mc^2",                  "page_idx": 3},
]
```

Note: For images, the parser outputs just the **file path** — it does not understand or describe the image content. That happens in Layer 2.

### Install Tiers

```
pip install -e .                    → text files only (no parser needed)
pip install -e ".[simple]"          → + PDF/Office text extraction (~2MB)
pip install -e ".[vlm]"             → + VLM extraction for PDFs/images via vision model (~15MB)
pip install -e ".[auto-vlm]"        → + auto-vlm per-page hybrid (PyMuPDF + pdfplumber, ~15MB)
pip install -e ".[paddle,docling]"  → + OCR, layout, tables, formulas (~1GB+)
```

### What PaddleOCR Extracts vs What VLM Adds

PaddleOCR's PP-StructureV3 is a powerful document analysis pipeline with real AI capabilities — but they are **specialized CV models**, not general-purpose vision-language models. Here's what it does:

**What PP-StructureV3 extracts from a PDF page (all CV-based, no LLM/VLM):**

| Content Type | What PP-StructureV3 Does | Output |
|-------------|-------------------------|--------|
| **Text paragraphs** | OCR + reading order recovery | `{"type": "text", "text": "extracted text..."}` |
| **Tables** | Table structure recognition (SLANeXt) → HTML/markdown | `{"type": "table", "table_body": "| col | col |..."}` |
| **Formulas** | Formula recognition (PP-FormulaNet) → LaTeX | `{"type": "equation", "latex": "E=mc^2"}` |
| **Charts** | Chart-to-table (PP-Chart2Table) → structured data | May output as table or image depending on chart type |
| **Images/figures** | Layout detection identifies the region, **extracts image file** | `{"type": "image", "img_path": "/path/to/saved.png"}` |

**The key distinction for images:** PP-StructureV3 does **identify** and **extract** images, and if it's a chart, PP-Chart2Table may even convert it to structured table data. But for photographs, diagrams, architecture drawings, screenshots, and other non-chart images, it can only save the raw image file to disk. It does not produce a text description of what the image depicts.

**What VLM adds (during ingestion, Layer 2):**

The `ImageModalProcessor` takes the saved image file and calls a general-purpose vision-language model (e.g., GPT-4o) that can:
- Describe what a photograph shows ("a team photo of 5 people in an office")
- Interpret diagrams ("a network architecture with 3 microservices connected via API gateway")
- Read handwritten notes or scanned text that OCR missed
- Provide semantic understanding ("this flowchart shows the customer onboarding process")
- Identify relationships between visual elements

**In other words: PaddleOCR extracts the structured content it can recognize (text, tables, formulas, chart data). VLM handles the semantic understanding of visual content that specialized CV models cannot interpret.**

| Parser Mode | Text/Tables/Formulas Extracted? | Images Extracted? | VLM Called During Ingestion? |
|-------------|-------------------------------|-------------------|------------------------------|
| `text` | Text + tables only (no OCR, no formulas) | No — images ignored | No |
| `vlm` | Text + tables via vision model | No — text extracted from page images | No (VLM used in Layer 1) |
| `auto-vlm` | Text pages: pdfplumber; image pages: VLM | No — text extracted from page images | No (VLM used in Layer 1) |
| `external-ocr` | Yes — full OCR, tables, formulas | Yes — saved to disk as files | Yes — ImageModalProcessor describes them |
| Text files (`.txt`, `.md`) | Direct read — no parser needed | N/A | No |

---

## 3. Layer 2: Ingestion (RAGAnything + LightRAG)

After parsing, `process_document()` in `kb_manager.py` calls `kb.rag.insert_content_list(content_list)`. RAGAnything's `insert_content_list()` then:

1. Calls `separate_content()` to split the list into **text blocks** (`type == "text"`) and **multimodal items** (`type != "text"` — images, tables, equations)
2. Sends text to LightRAG's text pipeline
3. Sends multimodal items to RAGAnything's modal processors

### The Handoff: Parsing → Ingestion

```
HybridParser output (content_list):
  [
    {"type": "text",  "text": "ACME Corp reported..."},        ─┐
    {"type": "text",  "text": "Revenue grew 15%..."},           ─┤─→ separate_content()
    {"type": "image", "img_path": "/path/to/chart.png"},        ─┤   splits into:
    {"type": "table", "table_body": "| Q4 | $50M |"},           ─┘
  ]
                                                                   │
                    ┌──────────────────────────────────────────────┘
                    │
         ┌──────── ▼ ────────┐         ┌─────────── ▼ ────────────┐
         │  text_content:     │         │  multimodal_items:        │
         │  "ACME Corp...    │         │  [                        │
         │   Revenue grew..."│         │    {type:image, img_path} │
         │                    │         │    {type:table, table_body│
         │  → LightRAG       │         │  ]                        │
         │    ainsert()       │         │  → Modal Processors       │
         │    (text LLM)      │         │    (VLM for images,       │
         │                    │         │     text LLM for tables)  │
         └────────────────────┘         └──────────────────────────┘
```

The image `img_path` from HybridParser is just a file reference. It is the `ImageModalProcessor` inside RAGAnything that **reads the actual image file, encodes it to base64, and sends it to the vision model** to generate a text description. Without this step, images would be unsearchable opaque file paths in the knowledge graph.

### 3.1 Text Ingestion (LightRAG — Text LLM Only)

```
Text blocks → concatenate → LightRAG ainsert()
```

**Step 1: Token-Based Chunking**
- Chunk size: **1,200 tokens** (default)
- Overlap: **100 tokens** between consecutive chunks
- Each chunk tracked with document ID and order index

**Step 2: Entity & Relationship Extraction (Text LLM, per chunk)**

LightRAG sends each chunk to the text LLM with an extraction prompt:

- **Entities** extracted as: `(name, type, description)`
  - Default types: Person, Organization, Location, Event, Concept, Method, etc.
  - Output format: `entity<|#|>ACME CORP<|#|>ORGANIZATION<|#|>A technology company...`
- **Relationships** extracted as: `(source, target, keywords, description)`
  - Output format: `relation<|#|>ACME CORP<|#|>JOHN DOE<|#|>CEO, founder<|#|>leads the company`

**Step 3: Gleaning Pass (Text LLM)**

After initial extraction, a correction pass asks the LLM to review its output and identify missed or incorrectly extracted entities. Default: 1 gleaning pass. This reduces extraction hallucination.

**Step 4: Description Merging & Summarization (Text LLM)**

When the same entity appears in multiple chunks:
- Descriptions concatenated with `<SEP>` separator
- If total exceeds **12,000 tokens** or **8+ descriptions**, triggers LLM summarization
- Summary capped at 1,200 tokens (recommended: 600 tokens)

**Step 5: Storage**

| What | Where | Purpose |
|------|-------|---------|
| Text chunks | `text_chunks` KV store + `chunks_vdb` vector DB | Raw text retrieval via cosine similarity |
| Entity nodes | Graph store + `entities_vdb` vector DB | Entity lookup via graph traversal + vector search |
| Relationships | Graph store + `relationships_vdb` vector DB | Relationship traversal + vector search |
| Full text | KV store | Caching, re-processing |

### 3.2 Multimodal Ingestion (RAGAnything Modal Processors)

```
Multimodal items → separate by type → concurrent processing via modal processors
```

RAGAnything processes each multimodal item through a **type-specific modal processor**:

#### Images — Vision Model (VLM) Used Here

This is where the **image file** from HybridParser gets converted into **searchable semantic knowledge**. PaddleOCR already extracted any text/tables/chart-data it could recognize, but the image itself (a photograph, diagram, screenshot, etc.) needs a VLM to understand:

```
HybridParser saved file            RAGAnything ImageModalProcessor
  /path/to/diagram.png       →     read file → base64 encode
  (PaddleOCR extracted it,         → gather surrounding text context (1-page window)
   but couldn't describe a          → send to Vision Model (e.g., GPT-4o):
   diagram semantically)              "Analyze this image. Context: system architecture..."
                                    → Vision model returns: entity name, type, description
```

The `ImageModalProcessor.generate_description_only()` method:
1. **Reads the image file** from the `img_path` that HybridParser extracted and saved to disk
2. **Encodes it to base64** for the vision model API
3. **Extracts surrounding text context** from the original content_list (1-page window) — so the vision model knows the image appeared in a document about "ACME Corp Q4 revenue"
4. **Calls the vision model** (e.g., GPT-4o) with image + context + analysis prompt
5. **Vision model returns**: entity name, entity type, detailed description/analysis

The resulting text description becomes:
- A **text chunk** stored in the vector DB — format: `"Image path: {path}\nCaption: {caption}\nAnalysis: {description}"`
- An **entity node** in the knowledge graph (e.g., "Revenue Chart" of type "image")
- Both are now **searchable by text similarity** — queries about "revenue trend" will match this image's description

**This is the only place VLM is used during ingestion.** Without this step, images would remain opaque file paths — present in the system but completely invisible to search and retrieval.

**When is this step skipped?**
- When using `PARSER=text` — SimpleParser cannot extract images, so no `type: "image"` items exist in the content_list
- When processing text-only files (`.txt`, `.md`, `.csv`) — these take the fast path and bypass parsing entirely
- When the document has no embedded images
- When PP-Chart2Table already converted a chart to structured table data — it may be output as `type: "table"` instead of `type: "image"`, going to the TableModalProcessor (text LLM) instead

#### Tables — Text LLM Only

```
table_body (markdown) → Text LLM → table analysis/summary
```

The `TableModalProcessor` sends the markdown table to the text LLM for analysis. No vision model needed — tables are already structured text from the parser.

#### Equations — Text LLM Only

```
latex formula → Text LLM → plain-text description
```

The `EquationModalProcessor` sends LaTeX to the text LLM for description. No vision model needed.

#### Concurrency

All multimodal items are processed concurrently using `asyncio.Semaphore` (default: 2 parallel items from LightRAG's `max_parallel_insert`).

### 3.3 Per-KB Concurrency Controls

- **Processing semaphore**: Max 5 concurrent document processing tasks per KB (configurable: `MAX_CONCURRENT_PROCESSING`)
- **Distributed lock**: `claim_for_processing()` atomic SQL UPDATE prevents duplicate processing across pods
- **Graph stats cache invalidation**: Cache cleared after each document insert

---

## 4. Layer 3: Retrieval (LightRAG Query)

### 4.1 Query Endpoints — 5 Options

| Endpoint | What It Does | VLM Used? |
|----------|-------------|-----------|
| `POST /query` | Standard KG + vector retrieval → text LLM answer | No |
| `POST /query/stream` | Same as `/query` but streaming response | No |
| `POST /query/context` | KG + vector retrieval → raw context only (no LLM) | No |
| `POST /query/multimodal` | Standard query with multimodal content in request | No |
| `POST /query/vlm` | Standard retrieval → finds images in context → VLM answer | **Yes** |

### 4.2 Query Modes

LightRAG supports 6 retrieval modes, each balancing precision vs. breadth:

#### Local Mode — Entity-Focused
```
Query → LLM extracts low-level keywords (entity names, specific terms)
      → Vector search on entity descriptions (cosine similarity)
      → Retrieve matching entities from knowledge graph
      → Find connected edges ranked by edge count
      → Fetch associated text chunks
```
**Best for:** Factual questions about specific entities ("What is ACME Corp's revenue?")

#### Global Mode — Relationship-Focused
```
Query → LLM extracts high-level keywords (themes, concepts)
      → Vector search on relationship descriptions
      → Retrieve matching relationships
      → Collect connected entities
      → Fetch associated text chunks
```
**Best for:** Conceptual questions about themes ("How does climate change affect fisheries?")

#### Hybrid Mode — Combined Local + Global
```
Query → Extract both low-level AND high-level keywords
      → Run entity search + relationship search in parallel
      → Round-robin merge results (alternating local/global)
      → Deduplicate entities/relations
```
**Best for:** General-purpose queries requiring both detail and breadth

#### Mix Mode (Default) — KG + Vector Search
```
Query → Run hybrid KG retrieval (local + global)
      → ALSO run pure vector search on raw document chunks
      → Round-robin merge: vector chunks → entity chunks → relation chunks
```
**Best for:** Most queries — combines structured KG with raw text fallback

#### Naive Mode — Pure Vector Search
```
Query → Vector similarity search on document chunks only
      → No knowledge graph traversal
      → Fastest retrieval path
```
**Best for:** Simple keyword-based queries, performance-critical scenarios

#### Bypass Mode — No Retrieval
```
Query → Sent directly to LLM without context
      → No retrieval at all
```
**Best for:** LLM-only reasoning, verification queries

### 4.3 Standard Query Execution (`/query` — Step by Step)

```
┌─ Stage 1: KB Resolution & Auth ──────────────────────────────────┐
│  HTTP request → verify API key → resolve KB by ID                │
│  → lazy-init RAGAnything instance if not loaded                  │
└──────────────────────────────────────────────────────────────────┘
         │
┌─ Stage 2: Metadata Filtering (InfoRAG layer) ────────────────────┐
│  If metadata_filters provided:                                    │
│    → Query DB for matching document IDs (AND-based intersection) │
│    → If 0 matches → return "No documents match" immediately      │
│    → Inject doc ID constraint into system prompt                  │
└──────────────────────────────────────────────────────────────────┘
         │
┌─ Stage 3: Keyword Extraction (Text LLM) ─────────────────────────┐
│  LLM extracts from the query:                                     │
│    → High-level keywords (themes, concepts)                       │
│    → Low-level keywords (entity names, specific terms)            │
│  Keyword extraction results cached (avoids re-extraction)         │
│  Fallback: if both lists empty & query < 50 chars, use raw query  │
│  Users can pre-supply keywords via hl_keywords/ll_keywords        │
└──────────────────────────────────────────────────────────────────┘
         │
┌─ Stage 4: Multi-Signal Retrieval (no LLM) ───────────────────────┐
│  Query embedding computed ONCE, reused across all searches below  │
│                                                                    │
│  Based on query mode:                                             │
│    LOCAL:  Entity VDB search (low-level keywords, top_k=40)      │
│            → get entity graph data + degree (batch)                │
│            → find connected edges, sort by (degree, weight) desc  │
│    GLOBAL: Relation VDB search (high-level keywords, top_k=40)   │
│            → get edge properties, find connected entities          │
│    MIX:    All of above + direct chunk VDB search (top_k=20)     │
│                                                                    │
│  All VDB searches filtered by cosine threshold >= 0.2             │
│  Hybrid/mix: round-robin merge local+global, deduplicate by name │
└──────────────────────────────────────────────────────────────────┘
         │
┌─ Stage 5: Entity/Relation Token Truncation (no LLM) ────────────┐
│  Apply per-type token budgets (lowest-similarity removed first):  │
│    → max_entity_tokens:   6,000                                   │
│    → max_relation_tokens: 8,000                                   │
│  Track which entities/relations survived for chunk collection     │
└──────────────────────────────────────────────────────────────────┘
         │
┌─ Stage 6: Chunk Collection & Picking (no LLM) ──────────────────┐
│  Collect text chunks from surviving entities/relations:            │
│                                                                    │
│  Chunk picking strategy (KG_CHUNK_PICK_METHOD):                   │
│    VECTOR (default): Compute cosine similarity between query      │
│      embedding and each chunk embedding → select top N by score   │
│    WEIGHT: Linear gradient — high-ranked entities get more chunks, │
│      low-ranked get fewer (min 1). Two-round allocation.          │
│                                                                    │
│  Chunks from relations exclude those already found via entities    │
│  Round-robin merge: vector chunks → entity chunks → relation      │
│  Cross-source deduplication by chunk_id                            │
└──────────────────────────────────────────────────────────────────┘
         │
┌─ Stage 7: Reranking & Final Truncation (optional external API) ──┐
│  If enable_rerank=True AND rerank_model_func configured:          │
│    → Send all merged chunks to reranker (Jina/Cohere/Aliyun API) │
│    → Long chunks split into overlapping windows (480 tokens,      │
│      32 token overlap), scores aggregated back to chunk level     │
│    → Filter out chunks below min_rerank_score threshold           │
│    → Sort by rerank score descending                               │
│                                                                    │
│  Apply chunk_top_k hard limit (default 20)                        │
│                                                                    │
│  Dynamic token budget for chunks:                                  │
│    available = max_total_tokens (30K) − system_prompt_tokens       │
│               − entity_context_tokens − relation_context_tokens   │
│               − query_tokens − 200 buffer                          │
│  Truncate chunks to fit available token budget                     │
└──────────────────────────────────────────────────────────────────┘
         │
┌─ Stage 8: Cache Check ──────────────────────────────────────────┐
│  Hash(mode, query, top_k, chunk_top_k, max_*_tokens,            │
│       hl_keywords, ll_keywords, user_prompt, enable_rerank)      │
│  Cache hit → return cached answer immediately                    │
│  Cache miss → continue to LLM generation                         │
└──────────────────────────────────────────────────────────────────┘
         │
┌─ Stage 9: Context Assembly & Answer Generation (Text LLM) ──────┐
│  Build prompt with:                                               │
│    → Knowledge Graph Data (entities + relationships as JSON)      │
│    → Document Chunks (raw text with reference IDs: DC1, DC2...)   │
│    → System prompt (with doc ID constraint if filtered)           │
│    → Conversation history (if multi-turn)                         │
│    → Response type hint (e.g., "Multiple Paragraphs")             │
│  Text LLM generates answer from assembled context                 │
│  Response cached for future identical queries                     │
└──────────────────────────────────────────────────────────────────┘
```

### 4.4 VLM Query Execution (`/query/vlm`)

The VLM query adds an extra pass **after** standard retrieval:

```python
# Step 1: Run standard LightRAG retrieval, but get raw prompt (no answer yet)
query_param = QueryParam(mode=mode, only_need_prompt=True)
raw_prompt = await lightrag.aquery(query, param=query_param)

# Step 2: Scan retrieved context for image path references
#   Regex finds: "Image path: /path/to/image.jpg" strings
#   These exist because ImageModalProcessor stores chunks as:
#   "Image path: {path}\nCaption: {caption}\nAnalysis: {description}"
enhanced_prompt, images_found = await _process_image_paths_for_vlm(raw_prompt)

# Step 3: If no images found, fall back to standard text query
if not images_found:
    return await lightrag.aquery(query, param=QueryParam(mode=mode))

# Step 4: Encode found images to base64, build interleaved message
#   [text context] [image1_base64] [more text] [image2_base64] ...
messages = _build_vlm_messages_with_images(enhanced_prompt, query)

# Step 5: Call VISION MODEL with text + images for final answer
result = await _call_vlm_with_multimodal_content(messages)
```

**How this connects to ingestion**: In Step 2, the regex finds `"Image path: ..."` strings in the retrieved context. These strings exist because `ImageModalProcessor` stored chunks in the format `"Image path: {path}\nCaption: ...\nAnalysis: ..."` during ingestion (Layer 2). The image file paths point to the same files that HybridParser extracted and saved to disk during parsing (Layer 1). So the full chain is:

```
Layer 1 (parse time):  PDF → HybridParser → saves chart.png to disk
Layer 2 (ingest time): chart.png → VLM → "Bar chart showing revenue..." → stored as chunk
Layer 3 (query time):  /query/vlm → retrieves chunk → finds "Image path: .../chart.png"
                       → reads chart.png from disk → base64 → VLM → answer with visual reasoning
```

**Key insight**: The `/query/vlm` endpoint is the **only query path that uses a vision model**. Standard `/query` is text-LLM only, even if the KB contains images — it just uses the text descriptions generated during ingestion.

**Two levels of image understanding:**
- `/query` (standard): Uses the **text description** of the image generated during ingestion — "the chart shows revenue growth from $35M to $50M". Good enough for factual questions.
- `/query/vlm`: Sends the **actual image pixels** to the vision model at query time — can answer questions about visual details like colors, trends, layout that the ingestion description may have missed.

### 4.5 Multi-KB Query

For cross-knowledgebase queries (via `POST /knowledgebases/query`):

```
Query → Fan-out to all specified KBs (asyncio.gather, parallel)
      → Each KB returns independent answer
      → If single KB: return directly
      → If multiple KBs: Text LLM merges answers:
          "Synthesize a single unified answer. Note conflicts."
      → Return merged response + per-KB breakdown
```

---

## 5. Accuracy Guarantees

### 5.1 Multi-Signal Retrieval

Unlike naive RAG (single vector search), InfoRAG retrieves from **three complementary signals**:

| Signal | What it Captures | Weakness Alone |
|--------|-----------------|----------------|
| Entity vector search | Specific facts about named entities | Misses relationships and context |
| Relationship vector search | Connections and interactions between entities | Misses entity details |
| Raw chunk vector search | Full document context | Misses structured knowledge |

The **mix** mode (default) combines all three, with round-robin merging to prevent any single signal from dominating.

### 5.2 Knowledge Graph Construction Quality

**Entity extraction accuracy** is maintained through:

1. **Typed extraction prompts**: LLM receives explicit entity type taxonomy, reducing ambiguity
2. **Gleaning pass**: After initial extraction, a correction pass forces the LLM to review its own output and identify missed entities — reduces extraction hallucination
3. **Description merging with summarization**: When entities appear across multiple chunks, descriptions are intelligently merged with LLM summarization (triggered at 12,000 tokens or 8+ descriptions)
4. **Undirected graph semantics**: Relationships are bidirectional, ensuring traversal works regardless of query direction

### 5.3 Retrieval Precision & Query Optimization

LightRAG applies a multi-stage optimization pipeline to maximize retrieval quality:

**Stage 1 — Dual Keyword Extraction:** The query is analyzed by an LLM to extract high-level keywords (themes, concepts) and low-level keywords (entity names, specific terms). This separation allows local mode to focus on entity details while global mode searches for thematic relationships. Keyword extraction results are cached to avoid redundant LLM calls.

**Stage 2 — Multi-Signal Search with Shared Embedding:** A single query embedding is computed once and reused across all vector searches (entity VDB, relationship VDB, chunk VDB). This avoids redundant embedding API calls.

**Stage 3 — Entity/Relationship Ranking:** Entities are ranked by graph degree (number of connections). Relationships are ranked by `(degree, weight)` descending — high-degree, high-weight relationships appear first. This prioritizes well-connected, strongly-weighted knowledge.

**Stage 4 — Chunk Picking Strategy:** Two strategies for selecting which text chunks to retrieve per entity/relation:
- **VECTOR** (default): Ranks all candidate chunks by cosine similarity to the query embedding — the most semantically relevant chunks win.
- **WEIGHT**: Linear gradient allocation — entities ranked higher in the retrieval get more chunks; lower-ranked entities get fewer (minimum 1). Two-round allocation redistributes unused quotas.

**Stage 5 — Reranking (optional):** When enabled, all merged chunks are sent to an external reranking API (Jina, Cohere, or Aliyun). Long chunks are split into overlapping windows (480 tokens, 32 overlap) and scores are aggregated back to chunk level. Chunks below `min_rerank_score` are filtered out. This provides a cross-encoder-style relevance signal on top of the initial cosine similarity retrieval.

**Stage 6 — Three-Tier Token Budget:** Separate token budgets for entities (6K), relations (8K), and total context (30K). Chunk token allocation is computed dynamically from whatever budget remains after entities, relations, system prompt, and query are accounted for. Lowest-similarity items are truncated first within each budget.

**Stage 7 — Cross-Source Deduplication:** Chunks discovered via entity lookup, relation lookup, and direct vector search are deduplicated by chunk ID. Relation chunks explicitly exclude chunks already found via entity lookup. Round-robin merging prevents any single signal from dominating.

**Stage 8 — Two-Level Response Caching:** Both keyword extraction results and full query responses are cached separately. The query cache key incorporates mode, query text, all token budgets, top-k values, keywords, user prompt, and rerank settings — ensuring cache hits only for truly identical queries.

**What LightRAG does NOT do:** HyDE (hypothetical document embedding), query decomposition into sub-queries, MMR (diversity-based selection), multi-hop/iterative retrieval, or local cross-encoder models (reranking requires an external API).

### 5.4 Multimodal Accuracy

- **Context-aware image processing**: During ingestion, each image is processed with surrounding document text (1-page window), so the vision model understands the image in context
- **Dedicated processors**: Images go to a vision model, tables and equations go to a text LLM — each model handles what it's best at
- **First-class graph entities**: Images and tables become entity nodes in the knowledge graph, discoverable via entity search alongside text entities
- **VLM query fallback**: If `/query/vlm` finds no image references in the retrieved context, it falls back to a standard text query — no wasted vision model calls

### 5.5 Metadata Filtering Accuracy

Metadata filtering operates at the **document level before retrieval**, not as a post-filter:

1. Database query resolves matching document IDs (AND-based intersection)
2. Document ID constraint injected into system prompt
3. LLM instructed to ignore content from non-matching documents

This ensures filtered queries never leak information from excluded documents.

---

## 6. Consistency Guarantees

### 6.1 Per-KB Isolation

Each knowledgebase has:
- **Isolated RAGAnything instance** with separate LightRAG engine
- **Separate storage directories** for vector, graph, KV, and doc status
- **Independent knowledge graph** — no entity/relationship leakage between KBs
- **Separate processing semaphore** — one KB's load doesn't block another

### 6.2 Deterministic Caching

LightRAG caches at multiple levels:

| Cache | Key | Purpose |
|-------|-----|---------|
| Query response cache | Hash(mode, query, top_k, tokens, keywords, prompt) | Identical queries return identical answers |
| Entity extraction cache | Hash(chunk content) | Same chunk always yields same entities |
| LLM response cache | Hash(prompt + parameters) | Avoids LLM non-determinism on repeated calls |
| Graph stats cache | Per-KB, 60s TTL | Avoids redundant full-graph scans |

Cache invalidation occurs when documents are inserted (graph stats cache cleared).

### 6.3 Distributed Consistency

For multi-pod deployments:

- **Distributed document lock**: `claim_for_processing()` uses atomic SQL UPDATE — only one pod processes a given document
- **Remote storage backends**: When all 4 storage dimensions use remote backends (PostgreSQL, Neo4j, Qdrant, Redis, etc.), all pods share the same data
- **UUID-based IDs**: `uuid.uuid4()` for KB, document, and batch IDs — no collision risk across pods

### 6.4 Processing Concurrency Control

- **Per-KB semaphore** (default: 5): Limits concurrent document processing tasks per KB, preventing resource exhaustion
- **LRU KB eviction** (configurable): When `max_loaded_kbs > 0`, least-recently-used KB instances are evicted from memory, with protection for KBs with active processing tasks

---

## 7. Configuration Reference

### Retrieval Parameters (LightRAG QueryParam)

| Parameter | Default | Env Var | Description |
|-----------|---------|---------|-------------|
| `mode` | `mix` | — | Retrieval mode: local/global/hybrid/mix/naive/bypass |
| `top_k` | 40 | `TOP_K` | Entities/relationships retrieved from KG vector search |
| `chunk_top_k` | 20 | `CHUNK_TOP_K` | Max chunks kept after reranking; also initial vector search limit |
| `max_entity_tokens` | 6,000 | `MAX_ENTITY_TOKENS` | Token budget for entity context |
| `max_relation_tokens` | 8,000 | `MAX_RELATION_TOKENS` | Token budget for relationship context |
| `max_total_tokens` | 30,000 | `MAX_TOTAL_TOKENS` | Master token budget for entire context window |
| `enable_rerank` | true | `RERANK_BY_DEFAULT` | Toggle reranking of retrieved chunks |
| `hl_keywords` | [] | — | Pre-supplied high-level keywords (bypasses LLM extraction) |
| `ll_keywords` | [] | — | Pre-supplied low-level keywords (bypasses LLM extraction) |
| `response_type` | "Multiple Paragraphs" | — | Controls LLM output format |

### Query Optimization Parameters (LightRAG instance-level)

| Parameter | Default | Env Var | Description |
|-----------|---------|---------|-------------|
| `kg_chunk_pick_method` | `VECTOR` | `KG_CHUNK_PICK_METHOD` | Chunk selection: VECTOR (cosine similarity) or WEIGHT (graph-degree-weighted) |
| `related_chunk_number` | 5 | `RELATED_CHUNK_NUMBER` | Chunks per entity/relation in KG retrieval |
| `cosine_better_than_threshold` | 0.2 | `COSINE_THRESHOLD` | Minimum cosine similarity for all VDB searches |
| `min_rerank_score` | 0.0 | `MIN_RERANK_SCORE` | Minimum rerank score to keep a chunk (filter threshold) |
| `enable_llm_cache` | true | — | Enable query response caching |
| `rerank_model_func` | None | — | Reranking function (Jina/Cohere/Aliyun, must be set programmatically) |

### Ingestion Parameters (LightRAG)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_token_size` | 1,200 | Document chunk size in tokens |
| `chunk_overlap_token_size` | 100 | Token overlap between chunks |
| `max_gleaning` | 1 | Entity extraction correction passes |
| `summary_context_size` | 12,000 | Token threshold triggering description summarization |
| `summary_max_tokens` | 1,200 | Max tokens for summarized descriptions |

### InfoRAG Scaling Parameters

| Parameter | Default | Env Var | Description |
|-----------|---------|---------|-------------|
| `max_concurrent_processing` | 5 | `MAX_CONCURRENT_PROCESSING` | Concurrent doc processing per KB |
| `max_batch_files` | 50 | `MAX_BATCH_FILES` | Max files per batch upload |
| `max_loaded_kbs` | 0 (unlimited) | `MAX_LOADED_KBS` | Max KB RAG instances in memory |
| `max_upload_size_mb` | 10 | `MAX_UPLOAD_SIZE_MB` | Max single file size |

### Storage Backends

| Dimension | Local (Default) | Remote Options |
|-----------|----------------|----------------|
| Vector | NanoVectorDB | PostgreSQL/pgvector, Qdrant, Milvus, MongoDB Atlas, FAISS |
| Graph | NetworkX | Neo4j, PostgreSQL, MongoDB |
| KV | JSON files | PostgreSQL, MongoDB, Redis |
| Doc Status | JSON file | PostgreSQL, MongoDB, Redis |

For horizontal scaling, all 4 dimensions must use remote backends.

---

## 8. Query Mode Selection Guide

| Scenario | Recommended Mode | Why |
|----------|-----------------|-----|
| General questions | `mix` (default) | Combines KG + vector search for best coverage |
| Entity-specific queries | `local` | Focuses on entity descriptions and direct connections |
| Thematic/conceptual queries | `global` | Leverages relationship descriptions for broad themes |
| Balanced queries | `hybrid` | Combines local + global without raw chunk fallback |
| Simple keyword search | `naive` | Fastest, bypasses KG entirely |
| LLM reasoning only | `bypass` | No retrieval, useful for follow-up reasoning |
| Image-heavy KBs | `mix` + `/query/vlm` | Standard retrieval + vision model for image reasoning |

---

## 9. End-to-End Example — Pharma Drug Discovery

**Scenario:** A pharmaceutical R&D team creates a KB called `"oncology-pipeline"` and uploads a clinical study PDF containing trial narrative text, a Kaplan-Meier survival curve image, and a patient response data table.

### Ingestion Flow

```
Clinical study PDF: "Phase II Trial of INF-4721 in NSCLC"
  │
  ├─ Layer 1: HybridParser (PPStructureV3 — CV models, no LLM/VLM)
  │    │
  │    │  OCR extracts text → reading order recovery → paragraph blocks
  │    │  SLANeXt recognizes table structure → HTML/markdown
  │    │  Layout detection identifies the KM curve as an image region → saves to disk
  │    │
  │    Output: [
  │      {"type":"text", "text":"INF-4721, a selective CDK4/6 inhibitor,
  │        demonstrated significant progression-free survival (PFS)
  │        benefit in patients with advanced NSCLC harboring KRAS G12C
  │        mutations. The study enrolled 142 patients across 12 sites..."},
  │      {"type":"text", "text":"Adverse events were manageable.
  │        Grade 3+ neutropenia occurred in 18% of patients. No treatment-
  │        related deaths were reported. Dose reductions were required
  │        in 12% of the cohort..."},
  │      {"type":"image", "img_path":"/abs/path/km_survival_curve.png"},
  │      {"type":"table", "table_body":"| Arm | ORR | mPFS | mOS |\n
  │        | INF-4721 | 42% | 7.3 mo | 18.2 mo |\n
  │        | Standard of Care | 19% | 3.8 mo | 12.1 mo |"}
  │    ]
  │
  ├─ Layer 2a: Text → LightRAG ainsert() — TEXT LLM only
  │    │
  │    │  Chunking: splits trial narrative into ~1200-token chunks
  │    │
  │    │  Entity extraction (per chunk, TEXT LLM):
  │    │    → INF-4721 (COMPOUND) — "A selective CDK4/6 inhibitor in Phase II"
  │    │    → KRAS G12C (BIOMARKER) — "Oncogenic mutation in NSCLC patients"
  │    │    → CDK4/6 (TARGET) — "Cyclin-dependent kinase 4 and 6"
  │    │    → NSCLC (DISEASE) — "Non-small cell lung cancer"
  │    │    → NEUTROPENIA (ADVERSE_EVENT) — "Grade 3+ in 18% of patients"
  │    │
  │    │  Relationship extraction (TEXT LLM):
  │    │    → INF-4721 ──inhibits──→ CDK4/6
  │    │    → INF-4721 ──treats──→ NSCLC
  │    │    → INF-4721 ──targets patients with──→ KRAS G12C
  │    │    → INF-4721 ──causes──→ NEUTROPENIA
  │    │    → KRAS G12C ──associated with──→ NSCLC
  │    │
  │    │  Gleaning pass: LLM reviews and catches missed entity
  │    │    → PROGRESSION-FREE SURVIVAL (ENDPOINT) — "7.3 months vs 3.8 months"
  │    │
  │    │  Storage:
  │    │    Vector DB: chunk embeddings + entity embeddings
  │    │    Graph DB:  entity nodes + relationship edges
  │    │    KV store:  chunk text + extraction cache
  │    │
  ├─ Layer 2b: Image → ImageModalProcessor — VISION MODEL
  │    │
  │    │  km_survival_curve.png → base64 encode
  │    │  → gather surrounding text context (1-page window):
  │    │    "INF-4721 demonstrated significant PFS benefit..."
  │    │  → VISION MODEL prompt: "Analyze this image in context of clinical trial"
  │    │  → Vision model returns:
  │    │    Entity: "Kaplan-Meier Survival Curve" (IMAGE)
  │    │    Description: "Kaplan-Meier plot comparing progression-free survival
  │    │      between INF-4721 arm (blue, median 7.3 months) and standard of
  │    │      care arm (red, median 3.8 months). Clear separation of curves
  │    │      beginning at 2 months. HR = 0.52 (95% CI: 0.38-0.71, p<0.001).
  │    │      Landmark PFS rates at 6 months: 58% vs 28%."
  │    │
  │    │  Stored as: text chunk in vector DB + entity node in graph
  │    │  → Now searchable by text: queries about "survival curves" or
  │    │    "hazard ratio" will match this description
  │    │
  └─ Layer 2c: Table → TableModalProcessor — TEXT LLM
       │
       │  Markdown table → TEXT LLM analysis:
       │    "Efficacy comparison table showing INF-4721 achieved superior
       │     ORR (42% vs 19%), mPFS (7.3 vs 3.8 months), and mOS
       │     (18.2 vs 12.1 months) compared to standard of care."
       │
       │  Stored as: text chunk + "Efficacy Comparison Table" entity in graph
       │  → Entity linked to INF-4721, NSCLC via relationships

Knowledge graph after ingestion:

    ┌──────────┐     inhibits     ┌────────┐
    │ INF-4721 │────────────────→│ CDK4/6 │
    │(COMPOUND)│                  │(TARGET)│
    └────┬─────┘                  └────────┘
         │ treats           targets patients with
         │                  ┌──────────────┐
         ▼                  │   KRAS G12C  │
    ┌─────────┐             │ (BIOMARKER)  │
    │  NSCLC  │←────────────┤              │
    │(DISEASE)│  associated │              │
    └─────────┘     with    └──────────────┘
         ▲
         │ causes
    ┌────────────┐     ┌──────────────────────┐
    │NEUTROPENIA │     │  KM Survival Curve   │
    │(ADVERSE_   │     │  (IMAGE — from VLM)  │
    │  EVENT)    │     │  HR=0.52, p<0.001    │
    └────────────┘     └──────────────────────┘
```

### Query 1: Entity-Specific (Local Mode)

```
Query: "What is the safety profile of INF-4721?"
  │
  ├─ Stage 3: Keyword extraction (TEXT LLM, cached)
  │    high=["drug safety", "adverse events"]
  │    low=["INF-4721", "safety profile", "toxicity"]
  │
  ├─ Stage 4: Multi-signal retrieval
  │    Entity VDB search → INF-4721 (0.91), NEUTROPENIA (0.78)
  │    Graph traversal → INF-4721 ──causes──→ NEUTROPENIA (degree: 5, weight: 0.8)
  │    Chunk VDB search → "Adverse events were manageable..." (0.84)
  │
  ├─ Stage 5: Token truncation (entities + relations fit within budget)
  │
  ├─ Stage 6: Chunk picking (VECTOR mode)
  │    Ranked by cosine similarity to query:
  │      1. "Adverse events were manageable. Grade 3+ neutropenia..." (0.87)
  │      2. "Dose reductions were required in 12%..." (0.79)
  │      3. "INF-4721, a selective CDK4/6 inhibitor..." (0.72)
  │    Cross-source deduplication applied
  │
  ├─ Stage 7: Reranking (Jina API) → reorders by relevance
  │    Chunk 1 (rerank: 0.94) → Chunk 2 (rerank: 0.81) → Chunk 3 (rerank: 0.65)
  │    All above min_rerank_score → all kept
  │    Dynamic token budget: 30K − prompts − entities − relations = ~18K for chunks
  │
  ├─ Stage 8: Cache miss → continue
  │
  └─ Stage 9: TEXT LLM generates answer:
       "INF-4721 demonstrated a manageable safety profile. The most notable
        adverse event was Grade 3+ neutropenia, occurring in 18% of patients.
        No treatment-related deaths were reported. Dose reductions were
        required in 12% of the cohort..."
```

### Query 2: Cross-Entity with Metadata Filter

```
Query: "Compare efficacy of CDK4/6 inhibitors in KRAS-mutant tumors"
  with metadata_filter: {"field_id": "mf-xxx", "operator": "eq", "value": "Phase II"}
  │
  ├─ Stage 2: Metadata filtering (InfoRAG layer)
  │    DB query → 3 documents match "Phase II" → doc IDs injected into prompt
  │
  ├─ Stage 3: Keyword extraction
  │    high=["CDK4/6 inhibitor efficacy", "KRAS mutation response"]
  │    low=["CDK4/6", "KRAS", "efficacy", "ORR", "PFS"]
  │
  ├─ Stage 4: Retrieval (scoped to 3 matching documents)
  │    Entity search: CDK4/6 (0.93), KRAS G12C (0.88), INF-4721 (0.82)
  │    Relation search: INF-4721 ──inhibits──→ CDK4/6 (0.90),
  │                     INF-4721 ──targets──→ KRAS G12C (0.87)
  │    Graph reveals: efficacy table entity connected to INF-4721
  │
  ├─ Stages 5-8: Truncation → chunk picking → reranking → cache check
  │
  └─ Stage 9: TEXT LLM generates comparative answer synthesized from
       entity descriptions, relationship context, and source chunks —
       all scoped to Phase II documents only
```

### Query 3: VLM Query (Visual Evidence)

```
Query: "Show me the survival data — does the KM curve support the PFS claims?"
  via POST /query/vlm
  │
  ├─ Stages 3-7: Standard retrieval (same as above)
  │    Retrieved context includes:
  │      Entity: "Kaplan-Meier Survival Curve" with description
  │      Chunk: "Image path: /abs/path/km_survival_curve.png
  │              Caption: Kaplan-Meier Survival Curve
  │              Analysis: KM plot comparing PFS, HR=0.52..."
  │
  ├─ VLM Step 1: Regex finds "Image path: .../km_survival_curve.png"
  │
  ├─ VLM Step 2: km_survival_curve.png → base64 encode
  │    Build interleaved message: [text context] + [KM curve image] + [query]
  │
  └─ VLM Step 3: VISION MODEL generates:
       "Yes, the Kaplan-Meier curve strongly supports the reported PFS benefit.
        The INF-4721 arm (blue) shows clear and sustained separation from
        standard of care (red) beginning around the 2-month mark. The median
        PFS of 7.3 months vs 3.8 months is visually consistent with the
        curve shapes. The hazard ratio of 0.52 indicates a 48% reduction
        in the risk of progression. The 6-month landmark PFS rates
        (58% vs 28%) align with the visual plateau in the INF-4721 arm."
```

### Why Knowledge Graph Matters Here

A naive RAG system (vector search only) might retrieve the right chunks for "What is the safety profile of INF-4721?" — but it would miss the **structured relationships**. The knowledge graph enables:

| Query Pattern | What KG Adds Over Naive Vector Search |
|--------------|--------------------------------------|
| "What does INF-4721 target?" | Direct graph traversal: INF-4721 ──inhibits──→ CDK4/6, instead of hoping the chunk mentions both in proximity |
| "What adverse events are linked to CDK4/6 inhibitors?" | Multi-hop: CDK4/6 ←──inhibits── INF-4721 ──causes──→ NEUTROPENIA |
| "Which biomarkers predict response?" | Relationship discovery: KRAS G12C ──targets patients with── INF-4721 ──treats──→ NSCLC |
| "Compare all compounds targeting CDK4/6" | Entity-centric fan-out: CDK4/6 node → all connected compound entities across multiple documents |

---

## 10. End-to-End Example — Clinical Trial Operations

**Scenario:** A clinical operations team manages regulatory submissions. They create a KB called `"trial-regulatory"` and upload multiple document types: a Clinical Study Report (CSR) PDF, a CONSORT flow diagram image, a protocol amendment Word document, and a site monitoring visit report.

### Multi-Document Ingestion

```
Document 1: CSR PDF — "Study ABC-301: Randomized Phase III Trial of
  Tezalorib vs Placebo in HER2+ Metastatic Breast Cancer"

  ├─ Layer 1: HybridParser (PPStructureV3)
  │    │  OCR + layout detection extracts:
  │    │    - 47 text blocks (study design, demographics, efficacy, safety)
  │    │    - 3 tables (demographics, primary/secondary endpoints, AEs)
  │    │    - 2 images (CONSORT diagram, waterfall plot)
  │    │    - 1 equation (Cox regression hazard model)
  │    │
  │    Output: 53 content blocks → separate_content() splits:
  │      text_content: 47 text blocks → LightRAG
  │      multimodal:   3 tables + 2 images + 1 equation → modal processors
  │
  ├─ Layer 2a: Text → LightRAG (TEXT LLM)
  │    │  47 text blocks → ~12 chunks (1200 tokens each)
  │    │
  │    │  Entities extracted across chunks:
  │    │    → TEZALORIB (COMPOUND) — "Selective PI3Kα inhibitor, oral, 300mg QD"
  │    │    → HER2+ MBC (DISEASE) — "HER2-positive metastatic breast cancer"
  │    │    → PI3Kα (TARGET) — "Phosphoinositide 3-kinase alpha catalytic subunit"
  │    │    → PIK3CA MUTATION (BIOMARKER) — "Activating mutation in 38% of patients"
  │    │    → STUDY ABC-301 (CLINICAL_TRIAL) — "Phase III, double-blind, 1:1 randomization"
  │    │    → DIARRHEA (ADVERSE_EVENT) — "Most common AE, Grade 3 in 22%"
  │    │    → HYPERGLYCEMIA (ADVERSE_EVENT) — "Grade 3+ in 15%, managed with metformin"
  │    │    → RASH (ADVERSE_EVENT) — "Any grade in 41%, Grade 3 in 8%"
  │    │    → FDA (REGULATORY_BODY) — "Breakthrough Therapy Designation granted"
  │    │    → IDMC (ORGANIZATION) — "Recommended continuation at interim analysis"
  │    │
  │    │  Relationships:
  │    │    → TEZALORIB ──inhibits──→ PI3Kα
  │    │    → TEZALORIB ──treats──→ HER2+ MBC
  │    │    → TEZALORIB ──causes──→ DIARRHEA, HYPERGLYCEMIA, RASH
  │    │    → PIK3CA MUTATION ──predicts response to──→ TEZALORIB
  │    │    → STUDY ABC-301 ──evaluates──→ TEZALORIB
  │    │    → FDA ──granted BTD to──→ TEZALORIB
  │    │    → IDMC ──reviewed──→ STUDY ABC-301
  │    │
  ├─ Layer 2b: Images → VISION MODEL
  │    │  CONSORT diagram → "CONSORT flow diagram showing 486 patients screened,
  │    │    412 randomized (206 tezalorib, 206 placebo), 18 screen failures due
  │    │    to HER2 status, 3 withdrew consent. 189 tezalorib and 194 placebo
  │    │    patients completed the study. Discontinuations: 17 tezalorib
  │    │    (9 AE, 5 progression, 3 withdrawal), 12 placebo."
  │    │  Waterfall plot → "Waterfall plot showing best percentage change in
  │    │    tumor size. 67% of tezalorib patients show tumor shrinkage vs 31%
  │    │    placebo. Deepest responses in PIK3CA-mutant subgroup."
  │    │
  ├─ Layer 2c: Tables → TEXT LLM
  │    │  Demographics table → analyzed, linked to STUDY ABC-301
  │    │  Endpoint table → "Primary endpoint met: mPFS 11.2 vs 5.7 months,
  │    │    HR=0.48. Key secondary: ORR 52% vs 26%."
  │    │  AE table → analyzed, linked to TEZALORIB, individual AE entities
  │    │
  └─ Layer 2d: Equation → TEXT LLM
       │  Cox model → "Multivariable Cox proportional hazards regression:
       │    HR = 0.48 (95% CI: 0.36-0.64), adjusted for PIK3CA status,
       │    prior lines of therapy, and ECOG performance status."


Document 2: Protocol Amendment (DOCX) — "Protocol Amendment 3: ABC-301"

  ├─ Layer 1: HybridParser (Docling — rule-based Office parsing)
  │    Output: text blocks describing dose modifications, new exclusion
  │    criteria, and updated endpoint definitions
  │
  └─ Layer 2: Text → LightRAG (TEXT LLM)
       │  New entities + relationships merged with existing graph:
       │    → DOSE MODIFICATION (PROTOCOL_ELEMENT) — new entity
       │    → TEZALORIB entity updated: description merged with dose
       │      reduction rules ("reduce to 200mg if Grade 3 diarrhea persists")
       │    → PROTOCOL AMENDMENT 3 ──modifies──→ STUDY ABC-301
       │    → DOSE MODIFICATION ──applies to──→ TEZALORIB
       │
       │  Entity merging: TEZALORIB now has descriptions from both CSR
       │    and protocol amendment. If combined text > 12,000 tokens,
       │    LLM summarization triggers to produce concise merged description.


Document 3: Site Monitoring Report (PDF) — "Site 07 Monitoring Visit Report"

  ├─ Layer 1: HybridParser (PPStructureV3)
  │    Text blocks + 1 table (query resolution log)
  │
  └─ Layer 2: Text → LightRAG (TEXT LLM)
       │  New entities:
       │    → SITE 07 (CLINICAL_SITE) — "Memorial Cancer Center, enrolled 28 patients"
       │    → PROTOCOL DEVIATION (COMPLIANCE_EVENT) — "3 minor deviations identified"
       │    → DATA QUERY (COMPLIANCE_EVENT) — "12 open queries, 8 resolved"
       │
       │  Relationships:
       │    → SITE 07 ──participates in──→ STUDY ABC-301
       │    → SITE 07 ──reported──→ PROTOCOL DEVIATION
       │    → PROTOCOL DEVIATION ──related to──→ DOSE MODIFICATION
```

### Knowledge Graph After 3 Documents

```
                    ┌──────────────┐
                    │     FDA      │
                    │(REGULATORY)  │
                    └──────┬───────┘
                  granted  │
                   BTD     │
    ┌──────────┐           │        inhibits       ┌────────┐
    │TEZALORIB │←──────────┘  ┌──────────────────→│ PI3Kα  │
    │(COMPOUND)│──────────────┘                    │(TARGET)│
    │ 300mg QD │                                    └────────┘
    └─┬──┬──┬──┘
      │  │  │  treats        ┌───────────┐    predicts     ┌─────────────┐
      │  │  └───────────────→│ HER2+ MBC │←──response to──│PIK3CA MUTATION│
      │  │                   │ (DISEASE) │                 │ (BIOMARKER)  │
      │  │                   └───────────┘                 └──────────────┘
      │  │  causes
      │  ├──────→ DIARRHEA (22% Grade 3)
      │  ├──────→ HYPERGLYCEMIA (15% Grade 3+)
      │  └──────→ RASH (8% Grade 3)
      │
      │  evaluated by                         ┌───────────────────┐
      └──────────────────→ STUDY ABC-301 ←────│ PROTOCOL AMEND. 3 │
                           (CLINICAL_TRIAL)   │ (modifies)        │
                                │              └───────────────────┘
                     participates in
                    ┌───────┴────────┐
                    │    SITE 07     │──reported──→ PROTOCOL DEVIATION
                    │(CLINICAL_SITE) │                    │
                    │ 28 patients    │            related to
                    └────────────────┘                    │
                                                  DOSE MODIFICATION
                                                  (200mg if Gr3 diarrhea)

    Image entities (from VLM):
      • CONSORT Flow Diagram — 486 screened, 412 randomized
      • Waterfall Plot — 67% tumor shrinkage in tezalorib arm
    Table entities:
      • Endpoint Summary Table — mPFS 11.2 vs 5.7 mo, HR=0.48
      • Demographics Table, AE Summary Table
```

### Query 4: Regulatory Submission Question (Global Mode)

```
Query: "Summarize the regulatory status and key efficacy findings for tezalorib"
  │
  ├─ Stage 3: Keyword extraction
  │    high=["regulatory status", "clinical efficacy", "drug approval"]
  │    low=["tezalorib", "FDA", "BTD", "PFS", "ORR"]
  │
  ├─ Stage 4: Multi-signal retrieval
  │    Entity VDB: TEZALORIB (0.93), FDA (0.82), STUDY ABC-301 (0.79)
  │    Relation VDB: FDA ──granted BTD to──→ TEZALORIB (0.91),
  │                  STUDY ABC-301 ──evaluates──→ TEZALORIB (0.86)
  │    Chunk VDB: "Breakthrough Therapy Designation granted..." (0.80)
  │    Graph traversal discovers connected efficacy table entity
  │
  ├─ Stages 5-8: Truncation → chunk picking → reranking → cache check
  │
  └─ Stage 9: TEXT LLM generates:
       "Tezalorib (selective PI3Kα inhibitor, 300mg QD) has received FDA
        Breakthrough Therapy Designation for HER2+ metastatic breast cancer.
        In the Phase III Study ABC-301 (N=412), tezalorib demonstrated
        significant PFS benefit: 11.2 vs 5.7 months (HR=0.48, 95% CI:
        0.36-0.64). ORR was 52% vs 26%. The IDMC recommended study
        continuation at interim analysis. Most common Grade 3+ AEs were
        diarrhea (22%), hyperglycemia (15%), and rash (8%)."
```

### Query 5: Cross-Document Compliance Query (Mix Mode)

```
Query: "Are there any protocol deviations at site 07 related to dose modifications?"
  │
  ├─ Stage 3: Keyword extraction
  │    high=["protocol compliance", "dose modification adherence"]
  │    low=["site 07", "protocol deviation", "dose modification"]
  │
  ├─ Stage 4: Multi-signal retrieval
  │    Entity VDB: SITE 07 (0.92), PROTOCOL DEVIATION (0.89),
  │                DOSE MODIFICATION (0.85)
  │    Graph traversal:
  │      SITE 07 ──reported──→ PROTOCOL DEVIATION ──related to──→ DOSE MODIFICATION
  │      DOSE MODIFICATION ──applies to──→ TEZALORIB
  │    Relation VDB: relationships connecting all three entities
  │    Chunk VDB: monitoring report text about deviations
  │
  │    *** KG advantage: graph traversal connects entities across 3 different
  │        documents (monitoring report → protocol amendment → CSR) that
  │        naive vector search would need to find in adjacent chunks ***
  │
  ├─ Stages 5-8: Truncation → chunk picking → reranking → cache check
  │
  └─ Stage 9: TEXT LLM generates answer synthesizing:
       - Deviation details from the monitoring report (Document 3)
       - Dose modification rules from the protocol amendment (Document 2)
       - Original dosing context from the CSR (Document 1)
       All linked via the knowledge graph — no single document contains
       the complete answer.
```

### Query 6: Multi-KB Query (Cross-Trial Comparison)

```
Query: "Compare PI3K inhibitor safety profiles across all trials"
  via POST /knowledgebases/query
  body: {"kb_ids": ["kb-oncology-pipeline", "kb-trial-regulatory"],
         "query": "Compare PI3K inhibitor safety across trials"}
  │
  ├─ Fan-out: query sent to both KBs in parallel (asyncio.gather)
  │
  ├─ KB "oncology-pipeline" returns:
  │    "INF-4721 (CDK4/6 inhibitor): neutropenia 18%, no deaths..."
  │
  ├─ KB "trial-regulatory" returns:
  │    "Tezalorib (PI3Kα inhibitor): diarrhea 22%, hyperglycemia 15%,
  │     rash 8%. Dose modifications required per Protocol Amendment 3..."
  │
  └─ LLM merges both answers:
       "Two PI3K-pathway inhibitors show distinct safety profiles.
        INF-4721 (CDK4/6): primarily hematologic toxicity (neutropenia 18%).
        Tezalorib (PI3Kα): primarily GI and metabolic (diarrhea 22%,
        hyperglycemia 15%). Different target selectivity drives
        different AE patterns. Both had manageable safety with
        dose modification protocols in place."
```

### Why Multi-Document KG Matters in Clinical Trials

| Challenge | How Knowledge Graph Solves It |
|-----------|------------------------------|
| **Information scattered across documents** | Protocol amendments, CSRs, monitoring reports, and IB each contain pieces. KG connects DOSE MODIFICATION (amendment) → TEZALORIB (CSR) → PROTOCOL DEVIATION (monitoring report) across document boundaries. |
| **Entity resolution across sources** | "Tezalorib" mentioned in all 3 documents is merged into a single entity node with combined description from all sources. No duplicate entities. |
| **Regulatory traceability** | Graph traversal: FDA ──granted BTD──→ TEZALORIB ←──evaluates── STUDY ABC-301 ←──participates── SITE 07. Full chain from regulator to site in one query. |
| **Safety signal detection** | Entity fan-out from TEZALORIB → all ADVERSE_EVENT entities, with severity and frequency from both the CSR and AE tables. Cross-document evidence aggregation. |
| **Cross-trial comparison** | Multi-KB query: each trial's KG independently answers, then LLM merges. Compares compounds, targets, and AE profiles without mixing raw document text across trials. |
