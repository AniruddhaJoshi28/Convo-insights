# InfoRAG

Enterprise-grade multimodal RAG (Retrieval-Augmented Generation) solution with multi-knowledgebase management, knowledge graph queries, and metadata-filtered retrieval.

Built on [FastAPI](https://fastapi.tiangolo.com/) + [LightRAG](https://github.com/HKUDS/LightRAG) + [RAGAnything](https://github.com/HKUDS/RAGAnything).

## Features

- **Multi-Knowledgebase** — Create isolated knowledge bases, each with its own documents, metadata, and RAG engine
- **Per-KB Model Configuration** — Override LLM and embedding models at the knowledgebase level, with fallback to global defaults
- **Per-KB Graph Control** — Enable or disable knowledge graph extraction per KB (default: enabled)
- **Four-Mode Document Parsing** — `text` (lightweight, ~2MB), `vlm` (vision model, ~15MB), `auto-vlm` (per-page hybrid: text + VLM), `external-ocr` (PaddleOCR+Docling, ~1GB+)
- **6 Query Modes** — local, global, hybrid, naive, mix, bypass
- **Streaming Responses** — NDJSON streaming for real-time query output
- **Knowledge Graph** — Per-KB entity/relationship extraction with graph query endpoints
- **Custom Metadata** — Define typed fields (string/number/date) per KB, assign to documents, filter queries by metadata
- **Configurable Storage Backends** — All 4 LightRAG storage dimensions (vector, graph, KV, doc_status) are configurable for horizontal     scaling
- **S3 Storage Support** — Cloud-native document storage with AWS S3 integration.
- **Automated Zip Processing** — Support for uploading and auto-extracting .zip archives.
- **Robust Error Handling** — Dedicated retry logic for failed document processing tasks.
- **Configurable Vector DB** — NanoVectorDB (default), Qdrant, Milvus, PostgreSQL/pgvector, MongoDB Atlas, FAISS, Weaviate, Elasticsearch
- **Multi-KB Query** — Fan-out queries across multiple KBs with LLM-powered answer merging
- **Batch Upload** — Upload and process multiple documents in a single operation
- **VLM-Enhanced Queries** — Vision-language model support for image-aware retrieval
- **API Key Auth** — Optional X-API-KEY header authentication

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI-compatible API key (for LLM, embedding, and vision models)

### Step 1: Install

```bash
# Clone the repository
git clone <repo-url> && cd inforag

# Create a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install core + dev dependencies
pip install -e ".[dev]"
```

This installs all core dependencies including FastAPI, uvicorn, LightRAG, RAGAnything, SQLAlchemy, and the `inforag` CLI command. No separate `requirements.txt` needed — `pyproject.toml` manages everything.

**Add parser support** (pick one or more based on your needs):

```bash
# Text parser — PDF/DOCX/PPTX/XLSX text extraction (~2MB)
pip install -e ".[simple]"

# VLM parser — uses vision model for PDF/image extraction (~15MB)
pip install -e ".[vlm]"

# Auto-VLM parser — per-page hybrid: text pages use pdfplumber, image pages use VLM (~15MB)
pip install -e ".[auto-vlm]"

# External-OCR parsers (OCR, layout analysis, tables, formulas)
pip install -e ".[paddle]"   # PaddleOCR for PDFs/images (~1GB+)
pip install -e ".[docling]"  # Docling for Office/HTML documents

# PostgreSQL support (production)
pip install -e ".[pg]"

# Combine multiple extras:
pip install -e ".[simple,vlm,dev]"
```

### Step 2: Configure

```bash
cp .env.example .env
# Edit .env — at minimum set LLM_API_KEY
```

Key settings in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_API_KEY` | _(required)_ | OpenAI-compatible API key |
| `LLM_MODEL` | `gpt-4o-mini` | LLM model for generation |
| `VISION_MODEL` | `gpt-4o-mini` | Vision-language model for image understanding |
| `VISION_API_KEY` | _(same as LLM)_ | API key for vision model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `DATABASE_URL` | `sqlite+aiosqlite:///./inforag.db` | SQLite or PostgreSQL |
| `VECTOR_STORAGE` | `NanoVectorDBStorage` | Vector DB backend (see below) |
| `GRAPH_STORAGE` | `NetworkXStorage` | Graph storage backend (see below) |
| `KV_STORAGE` | `JsonKVStorage` | KV storage backend (see below) |
| `DOC_STATUS_STORAGE` | `JsonDocStatusStorage` | Doc status storage backend (see below) |
| `PARSER` | `text` | Parser mode: `text`, `vlm`, `auto-vlm`, or `external-ocr` (see below) |
| `MAX_UPLOAD_SIZE_MB` | `10` | Max single file upload size in MB |
| `MAX_BATCH_FILES` | `50` | Max files per batch upload request |
| `MAX_CONCURRENT_PROCESSING` | `5` | Max concurrent doc processing tasks per KB |
| `MAX_LOADED_KBS` | `0` | Max loaded KB RAG instances in memory (0 = unlimited) |
| `API_KEY` | _(empty = no auth)_ | Optional API key for authentication |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `WORKERS` | `1` | Number of uvicorn worker processes |

### Step 3: Start the API Server

```bash
# Option 1: Use the CLI command (reads HOST, PORT, WORKERS from .env)
inforag

# Option 2: Use uvicorn directly (useful for development)
python -m uvicorn inforag.main:app --host 0.0.0.0 --port 8000

# Option 3: With auto-reload for development
python -m uvicorn inforag.main:app --host 0.0.0.0 --port 8000 --reload

# Option 4: Multiple workers for production
python -m uvicorn inforag.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Step 4: Verify

```bash
# Health check
curl http://localhost:8000/api/v1/health

# Check parser status
curl http://localhost:8000/api/v1/config/parsers

# Check storage backends
curl http://localhost:8000/api/v1/config/storage-backends
```

API docs available at: `http://localhost:8000/docs` (Swagger) or `http://localhost:8000/redoc`

### Startup Sequence

When the server starts, it performs the following initialization:

1. **Load configuration** — reads `.env` file via pydantic-settings
2. **Create directories** — ensures `rag_storage/`, `uploads/`, `parser_output/`, `knowledgebases/` exist
3. **Initialize database** — connects to SQLite/PostgreSQL, creates tables if missing (no migrations needed)
4. **Initialize RAG service** — sets up global config and health monitoring
5. **Initialize KB manager** — loads existing knowledgebases from DB into memory (RAG instances are lazy-loaded on first use)
6. **Log backend info** — reports vector storage backend and any missing env vars
7. **Ready** — API starts accepting requests

## Usage

### Create a Knowledgebase

```bash
curl -X POST http://localhost:8000/api/v1/knowledgebases \
  -H "Content-Type: application/json" \
  -d '{"name": "My KB", "description": "Product documentation"}'
```

#### Per-KB Model Configuration

Each KB can optionally override the global LLM and embedding settings. If not set, the KB uses the global env defaults.

```bash
curl -X POST http://localhost:8000/api/v1/knowledgebases \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Custom Model KB",
    "description": "Uses a different LLM and embedding model",
    "llm_model": "gpt-4o",
    "llm_api_base": "https://api.openai.com/v1",
    "llm_api_key": "sk-...",
    "embedding_model": "text-embedding-3-large",
    "embedding_api_base": "https://api.openai.com/v1",
    "embedding_api_key": "sk-...",
    "embedding_dimensions": 3072,
    "embedding_max_tokens": 8192,
    "graph_enabled": true
  }'
```

| Field | Default | Description |
|-------|---------|-------------|
| `llm_model` | global `LLM_MODEL` | LLM model for this KB |
| `llm_api_base` | global `LLM_API_BASE` | LLM API base URL |
| `llm_api_key` | global `LLM_API_KEY` | LLM API key (not returned in responses) |
| `embedding_model` | global `EMBEDDING_MODEL` | Embedding model for this KB |
| `embedding_api_base` | global `EMBEDDING_API_BASE` | Embedding API base URL |
| `embedding_api_key` | global `EMBEDDING_API_KEY` | Embedding API key (not returned in responses) |
| `embedding_dimensions` | global `EMBEDDING_DIMENSIONS` | Embedding vector dimensions |
| `embedding_max_tokens` | global `EMBEDDING_MAX_TOKENS` | Max tokens for embedding |
| `graph_enabled` | `true` | Enable/disable knowledge graph extraction |

Model config can also be updated via `PATCH /api/v1/knowledgebases/{id}`. Changing model config triggers RAG re-initialization for the KB.

#### Per-KB Graph Isolation

By default, every KB builds a knowledge graph during document ingestion — LightRAG extracts entities and relationships, stores them in the graph backend, and uses them for `local`, `global`, `hybrid`, and `mix` query modes.

Setting `graph_enabled: false` disables graph extraction for that KB:

```bash
# Create a KB without knowledge graph
curl -X POST http://localhost:8000/api/v1/knowledgebases \
  -H "Content-Type: application/json" \
  -d '{"name": "Vector-Only KB", "graph_enabled": false}'

# Or disable graph on an existing KB
curl -X PATCH http://localhost:8000/api/v1/knowledgebases/{kb_id} \
  -H "Content-Type: application/json" \
  -d '{"graph_enabled": false}'
```

**How it works:**
- When `graph_enabled=false`, the KB's graph storage is replaced with `NullGraphStorage` — a no-op implementation that silently discards all graph writes
- Document ingestion still works (text is chunked and embedded in the vector store), but no entities or relationships are extracted
- The `naive` query mode (vector search only) works normally; graph-dependent modes (`local`, `global`, `hybrid`, `mix`) return results based on vector search alone
- Graph API endpoints (`/graph/stats`, `/graph/entities`, etc.) return empty results for that KB
- This is a per-KB setting — other KBs in the same deployment are unaffected

**When to use:**
- KBs where entity extraction adds noise (e.g., raw logs, structured data, code)
- Faster document ingestion (skips LLM-based entity/relationship extraction)
- Reduced LLM API costs (graph extraction requires additional LLM calls per document)
- When only vector similarity search (`naive` mode) is needed

### Upload a Document

```bash
curl -X POST http://localhost:8000/api/v1/knowledgebases/{kb_id}/documents \
  -F "file=@document.pdf"
```

### Process the Document

```bash
curl -X POST http://localhost:8000/api/v1/knowledgebases/{kb_id}/documents/{doc_id}/process
```

### Query

```bash
curl -X POST http://localhost:8000/api/v1/knowledgebases/{kb_id}/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key features?", "mode": "mix"}'
```

### Query with Metadata Filters

```bash
curl -X POST http://localhost:8000/api/v1/knowledgebases/{kb_id}/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Latest policies",
    "metadata_filters": [
      {"field_id": "mf-abc123", "operator": "eq", "value": "legal"}
    ]
  }'
```

## Document Parsing

InfoRAG uses a **four-mode parser architecture** controlled by the `PARSER` env var. Old mode names (`auto`, `simple`, `advanced`, `hybrid`) are accepted as backward-compatible aliases.

### Parser Modes

| `PARSER=` | Behavior |
|-----------|----------|
| `text` (default) | Lightweight text extraction via pdfplumber, python-docx, etc. |
| `vlm` | All PDF pages rendered as images → vision model extracts text/tables |
| `auto-vlm` | Per-page hybrid: text-only pages use pdfplumber, image-containing pages use VLM |
| `external-ocr` | PaddleOCR PP-StructureV3 (PDFs/images) + Docling (Office/HTML) |

**Backward-compatible aliases:** `simple` → `text`, `advanced` → `external-ocr`, `hybrid` → `external-ocr`, `auto` → `text`

### Install Tiers

```bash
pip install -e .                    # Text files only (.txt, .md, .csv)
pip install -e ".[simple]"          # + PDF/DOCX/PPTX/XLSX text extraction (~2MB)
pip install -e ".[vlm]"             # + VLM extraction for PDFs/images via vision model (~15MB)
pip install -e ".[auto-vlm]"        # + Auto-VLM per-page hybrid (PyMuPDF + pdfplumber, ~15MB)
pip install -e ".[paddle,docling]"  # + OCR, layout analysis, tables, formulas (~1GB+)
```

### Routing by File Type

| File Types | Text Parser | VLM Parser | Auto-VLM Parser | External-OCR Parser |
|------------|------------|------------|-----------------|---------------------|
| Text (TXT, MD, CSV) | Direct insert | Direct insert | Direct insert | Direct insert |
| PDF | pdfplumber (text + tables) | Vision model (all pages) | Per-page: pdfplumber or VLM | PaddleOCR PP-StructureV3 |
| Images (PNG, JPG, BMP, TIFF) | Not supported | Vision model extraction | Vision model extraction | PaddleOCR PP-StructureV3 |
| DOCX | python-docx | Falls back to text | Falls back to text | Docling |
| PPTX | python-pptx | Falls back to text | Falls back to text | Docling |
| XLSX | openpyxl | Falls back to text | Falls back to text | Docling |
| Legacy Office (DOC, PPT, XLS) | Not supported | Not supported | Not supported | Docling |
| HTML (HTML, HTM, XHTML) | Not supported | Not supported | Not supported | Docling |

### VLM Parser Mode

The `vlm` parser mode uses your configured vision model (e.g., GPT-4o) to extract text and tables from document page images. No heavy ML dependencies required — just PyMuPDF (~15MB) for PDF→image conversion.

**How it works:** PDF pages are rendered as images → each page image is sent to the vision model with an extraction prompt → the model returns structured text and tables → content flows through LightRAG's full entity extraction pipeline for proper knowledge graph construction.

**Key advantage:** Handles scanned PDFs, handwritten documents, and complex layouts using any vision-capable LLM. Office docs (`.docx`, `.pptx`, `.xlsx`) automatically fall back to the text parser.

### Auto-VLM Parser Mode

The `auto-vlm` mode provides per-page intelligent routing for PDFs. Each page is analyzed for embedded images — text-only pages are extracted with pdfplumber (fast, no API calls), while pages containing images are rendered and sent to the vision model.

**Image detection sub-modes** (set via `AUTO_VLM_DETECTION` env var):

| Sub-mode | Method | Catches |
|----------|--------|---------|
| `embedded` (default) | pdfplumber `page.images` | Embedded raster images (photos, scanned figures) |
| `render` | PyMuPDF `get_images()` + `get_drawings()` | Raster images + vector charts/diagrams |

**Key advantage:** Minimizes vision model API calls by only sending pages that actually contain visual content. A 50-page PDF with 5 image pages results in 5 VLM calls instead of 50.

### How It Works

1. Upload a document to a knowledgebase
2. Call the process endpoint
3. **Text files** (`.txt`, `.md`, `.csv`) — read directly, inserted via LightRAG (fast path)
4. **PDF/Office files** — routed to the appropriate parser based on `PARSER` mode
5. **Images** — VLM, auto-vlm, or external-ocr parser; **HTML** — external-ocr only
6. Parser returns structured content blocks (text, tables, formulas, images)
7. RAGAnything chunks the content and builds the knowledge graph + vector embeddings

Check parser status: `GET /api/v1/config/parsers`

> **Windows note:** PaddleOCR requires PaddlePaddle 3.1.0 for CPU mode (`pip install paddlepaddle==3.1.0`).

## Vector DB Backends

InfoRAG supports 8 vector database backends. The first 6 are built into LightRAG; Weaviate and Elasticsearch are InfoRAG external adapters (registered at import time, no LightRAG source modifications). Set `VECTOR_STORAGE` in `.env`:

| Backend | `VECTOR_STORAGE` Value | Required Env Vars | Metadata Filter |
|---------|----------------------|-------------------|-----------------|
| NanoVectorDB | `NanoVectorDBStorage` | _(none)_ | Post-query |
| FAISS | `FaissVectorDBStorage` | _(none)_ | Post-query |
| PostgreSQL/pgvector | `PGVectorStorage` | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DATABASE` | Native |
| Milvus | `MilvusVectorDBStorage` | `MILVUS_URI` | Native |
| Qdrant | `QdrantVectorDBStorage` | `QDRANT_URL` | Native |
| MongoDB Atlas | `MongoVectorDBStorage` | `MONGO_URI`, `MONGO_DATABASE` | Native |
| Weaviate | `WeaviateVectorDBStorage` | `WEAVIATE_URL` | Native |
| Elasticsearch | `ElasticVectorDBStorage` | `ELASTICSEARCH_URL` | Native |

Example — switch to Qdrant:
```env
VECTOR_STORAGE=QdrantVectorDBStorage
QDRANT_URL=http://localhost:6333
```

Example — switch to Weaviate:
```env
VECTOR_STORAGE=WeaviateVectorDBStorage
WEAVIATE_URL=http://localhost:8080
# Optional:
WEAVIATE_API_KEY=your-key
WEAVIATE_GRPC_HOST=localhost
WEAVIATE_GRPC_PORT=50051
```

Example — switch to Elasticsearch:
```env
VECTOR_STORAGE=ElasticVectorDBStorage
ELASTICSEARCH_URL=http://localhost:9200
# Optional:
ELASTICSEARCH_API_KEY=your-key
# Or username/password:
ELASTICSEARCH_USERNAME=elastic
ELASTICSEARCH_PASSWORD=changeme
```

**External adapter install:** Weaviate and Elasticsearch require their client libraries:
```bash
pip install weaviate-client>=4.0.0        # For Weaviate
pip install elasticsearch[async]>=8.0.0   # For Elasticsearch
```

Check active backend: `GET /api/v1/config/vector-backends`

## Horizontal Scaling

InfoRAG supports horizontal scaling (multiple pods/replicas) when all 4 LightRAG storage dimensions use remote backends instead of file-based defaults.

### Storage Dimensions

LightRAG uses 4 storage systems. By default, 3 of them store data as local files:

| Dimension | Default (local) | Purpose |
|-----------|----------------|---------|
| `VECTOR_STORAGE` | `NanoVectorDBStorage` | Vector embeddings |
| `GRAPH_STORAGE` | `NetworkXStorage` | Knowledge graph (`.graphml` files) |
| `KV_STORAGE` | `JsonKVStorage` | Chunk metadata (7 JSON files per KB) |
| `DOC_STATUS_STORAGE` | `JsonDocStatusStorage` | Document processing status |

**Problem with local storage:** When running multiple pods, each pod has its own local files. If a pod dies, its graph/KV data is lost. Two pods writing locally means their state diverges.

### Remote Backend Options

| Dimension | PostgreSQL | Neo4j | MongoDB | Redis | Other |
|-----------|-----------|-------|---------|-------|-------|
| Graph | `PGGraphStorage` | `Neo4JStorage` | `MongoGraphStorage` | — | — |
| KV | `PGKVStorage` | — | `MongoKVStorage` | `RedisKVStorage` | — |
| Doc Status | `PGDocStatusStorage` | — | `MongoDocStatusStorage` | `RedisDocStatusStorage` | — |
| Vector | `PGVectorStorage` | — | `MongoVectorDBStorage` | — | Qdrant, Milvus, Weaviate, Elasticsearch |

LightRAG reads connection env vars directly (e.g., `NEO4J_URI`, `POSTGRES_USER`, `REDIS_URI`).

### Example Production `.env`

```env
# Vector storage (Qdrant)
VECTOR_STORAGE=QdrantVectorDBStorage
QDRANT_URL=http://qdrant:6333

# Graph storage (Neo4j)
GRAPH_STORAGE=Neo4JStorage
NEO4J_URI=bolt://neo4j:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=secret

# KV + doc status storage (PostgreSQL)
KV_STORAGE=PGKVStorage
DOC_STATUS_STORAGE=PGDocStatusStorage
POSTGRES_USER=inforag
POSTGRES_PASSWORD=secret
POSTGRES_DATABASE=inforag
POSTGRES_HOST=postgres

# InfoRAG metadata DB
DATABASE_URL=postgresql+asyncpg://inforag:secret@postgres:5432/inforag
```

### Scaling Readiness Check

```bash
curl http://localhost:8000/api/v1/config/storage-backends
```

Returns `scaling_ready: true` when all 4 dimensions use remote backends. Also includes per-dimension details and env var configuration status.

### Safety Features

- **Distributed document lock** — Atomic database claim prevents two pods from processing the same document simultaneously
- **UUID-based IDs** — Globally unique IDs (no per-process counters) eliminate ID collisions across pods

## Enterprise Scaling

InfoRAG includes several features designed for production deployments handling hundreds to thousands of documents per knowledgebase.

### Upload Security

- **File size limits** — Each uploaded file is validated against `MAX_UPLOAD_SIZE_MB` (default 10MB). Oversized files are rejected with a `413 FILE_TOO_LARGE` error before any processing begins.
- **Filename sanitization** — Uploaded filenames are sanitized to prevent path traversal and injection attacks. Directory components, `..` sequences, and unsafe characters are stripped. Both POSIX and Windows path separators are handled.
- **Batch file count limit** — Batch uploads are capped at `MAX_BATCH_FILES` (default 50) files per request. Exceeding the limit returns a `400 BATCH_TOO_LARGE` error before reading any file content.

### Processing Concurrency

Each knowledgebase uses an `asyncio.Semaphore` to limit concurrent document processing tasks. Controlled by `MAX_CONCURRENT_PROCESSING` (default 5). Background tasks are created immediately (for tracking) but throttle at the semaphore before doing real work. This prevents a large batch upload from overwhelming LLM/embedding API rate limits.

### Graph Stats Caching

Graph statistics (`GET /{kb_id}/graph/stats`) are cached per-KB with a 60-second TTL. The cache is automatically invalidated when new documents are processed. Entity edge lookups use indexed `get_node_edges()` (O(degree)) instead of scanning all edges (O(E)).

### KB Memory Eviction (LRU)

When `MAX_LOADED_KBS` is set to a positive number, InfoRAG limits how many knowledgebase RAG instances are loaded in memory simultaneously. Least-recently-used instances are evicted when the limit is reached and a new KB needs initialization.

- **LRU tracking** — Every KB access (query, process, graph operation) marks the KB as recently used
- **Active-task protection** — KBs with in-progress processing tasks are never evicted
- **Lazy re-initialization** — Evicted KBs are automatically re-loaded on next access
- **Default: unlimited** — Set to `0` (default) to disable eviction and keep all KBs loaded

## Retrieval Pipeline

For a deep-dive into how documents are parsed, ingested, and queried — including the three-layer architecture (HybridParser → RAGAnything → LightRAG), VLM usage, and PaddleOCR's CV capabilities — see [`docs/retrieval-pipeline.md`](docs/retrieval-pipeline.md).

## API Reference

44 endpoints organized into 9 groups. KB is the foundational construct — all document, query, and graph operations are KB-scoped. Full interactive docs at `/docs`.

### Health & Configuration
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/health` | Liveness check |
| GET | `/api/v1/health/ready` | Readiness probe |
| GET | `/api/v1/config` | System configuration |
| GET | `/api/v1/config/parsers` | Parser status |
| GET | `/api/v1/config/vector-backends` | Vector DB backends |
| GET | `/api/v1/config/storage-backends` | All storage backends + scaling readiness |

### Knowledgebases
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/knowledgebases` | Create KB |
| GET | `/api/v1/knowledgebases` | List KBs |
| GET | `/api/v1/knowledgebases/{id}` | Get KB |
| PATCH | `/api/v1/knowledgebases/{id}` | Update KB |
| DELETE | `/api/v1/knowledgebases/{id}` | Delete KB |
| GET | `/api/v1/knowledgebases/{id}/stats` | KB statistics |

### KB Metadata Fields
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/knowledgebases/{id}/metadata` | Create field |
| GET | `/api/v1/knowledgebases/{id}/metadata` | List fields |
| PATCH | `/api/v1/knowledgebases/{id}/metadata/{field_id}` | Rename field |
| DELETE | `/api/v1/knowledgebases/{id}/metadata/{field_id}` | Delete field |

### KB Documents
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/knowledgebases/{id}/documents` | Upload document |
| GET | `/api/v1/knowledgebases/{id}/documents` | List documents (filter, sort, search) |
| GET | `/api/v1/knowledgebases/{id}/documents/{doc_id}` | Get document |
| PATCH | `/api/v1/knowledgebases/{id}/documents/{doc_id}` | Update document |
| DELETE | `/api/v1/knowledgebases/{id}/documents/{doc_id}` | Delete document |
| POST | `/api/v1/knowledgebases/{id}/documents/{doc_id}/process` | Process document |
| POST | `/api/v1/knowledgebases/{id}/documents/{doc_id}/retry` | Retry failed processing |
| GET | `/api/v1/knowledgebases/{id}/documents/{doc_id}/metadata` | Get doc metadata |
| PUT | `/api/v1/knowledgebases/{id}/documents/{doc_id}/metadata` | Set doc metadata |
| POST | `/api/v1/knowledgebases/{id}/documents/metadata` | Batch set metadata |
| POST | `/api/v1/knowledgebases/{id}/documents/bulk` | Bulk enable/disable/delete |
| POST | `/api/v1/knowledgebases/{id}/documents/text` | Insert raw text |

### KB Queries
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/knowledgebases/{id}/query` | Query KB |
| POST | `/api/v1/knowledgebases/{id}/query/stream` | Streaming query |
| POST | `/api/v1/knowledgebases/{id}/query/context` | Context only (no LLM) |
| POST | `/api/v1/knowledgebases/{id}/query/multimodal` | Multimodal query |
| POST | `/api/v1/knowledgebases/{id}/query/vlm` | VLM-enhanced query |

### KB Knowledge Graph
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/knowledgebases/{id}/graph/stats` | Graph statistics |
| GET | `/api/v1/knowledgebases/{id}/graph` | Full graph data |
| GET | `/api/v1/knowledgebases/{id}/graph/labels` | Entity labels |
| GET | `/api/v1/knowledgebases/{id}/graph/labels/popular` | Top entity labels |
| GET | `/api/v1/knowledgebases/{id}/graph/subgraph` | Subgraph around entity |
| GET | `/api/v1/knowledgebases/{id}/graph/entities/{name}` | Entity details |
| GET | `/api/v1/knowledgebases/{id}/graph/entities/{name}/exists` | Check entity exists |

### Batch Operations
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/knowledgebases/{id}/batches` | Batch upload |
| GET | `/api/v1/knowledgebases/{id}/batches` | List batches |
| GET | `/api/v1/knowledgebases/{id}/batches/{batch_id}` | Batch status |
| POST | `/api/v1/knowledgebases/{id}/batches/{batch_id}/process` | Process batch |

### Multi-KB Query
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/knowledgebases/query` | Query multiple KBs with merge |

### Images
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/images/{doc_id}/{filename}` | Serve parsed images |

## Custom Metadata System

Define custom fields per knowledgebase, assign values to documents, and filter queries.

### Supported Field Types
- `string` — Text values, supports `contains` operator
- `number` — Numeric values, supports range operators
- `date` — ISO date values, supports range operators

### Filter Operators
`eq`, `ne`, `gt`, `lt`, `gte`, `lte`, `contains`

### Example Workflow

```bash
# 1. Create a metadata field
curl -X POST .../knowledgebases/{kb_id}/metadata \
  -d '{"name": "department", "field_type": "string"}'
# Returns: {"id": "mf-abc123", "name": "department", ...}

# 2. Assign value to a document
curl -X PUT .../knowledgebases/{kb_id}/documents/{doc_id}/metadata \
  -d '{"metadata": [{"field_id": "mf-abc123", "value": "engineering"}]}'

# 3. Query with filter
curl -X POST .../knowledgebases/{kb_id}/query \
  -d '{
    "query": "deployment process",
    "metadata_filters": [{"field_id": "mf-abc123", "operator": "eq", "value": "engineering"}]
  }'
```

## Database

### SQLite (default)
Zero configuration. Database file created automatically at `./inforag.db`.

### PostgreSQL (production)
```env
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/inforag
```

Apply schema: `psql -f scripts/pg_schema.sql`

Install driver: `pip install -e ".[pg]"`

## Development

### Run Tests

```bash
pip install -e ".[dev]"

# All tests (350+ unit + 45 integration + 40 E2E)
python -m pytest tests/ -v

# Unit tests only (fast, no real RAG init)
python -m pytest tests/ -m "not integration" -v

# Integration tests only (real RAG + DB, mocked LLM)
python -m pytest tests/integration/ -v

# E2E API test (40 tests, requires running server on localhost:8000)
python scripts/e2e_test.py
```

400+ tests covering all KB-scoped endpoints, DB operations, metadata, knowledge graph, vector/storage backends (including Weaviate and Elasticsearch adapters), horizontal scaling, distributed locking, auth, parsers (pdfplumber tables, pypdf fallback, text + vlm + auto-vlm + external-ocr modes), upload security, batch upload/ingestion, graph optimization, RAG initialization, KB lifecycle, per-KB model configuration, and document processing.

### Lint

```bash
ruff check src/ tests/
```

### Project Structure

```
src/inforag/
  main.py              # FastAPI app & lifespan
  config.py            # Settings (Pydantic BaseSettings + .env)
  dependencies.py      # Dependency injection
  exceptions.py        # Custom exceptions
  vector_backends.py   # Vector DB backend registry (backward compat)
  upload_security.py   # File size validation & filename sanitization
  storage_backends.py  # All 4 storage dimension registries
  db/                  # Database layer (SQLAlchemy 2.0 async)
    engine.py          # Connection management
    models.py          # ORM models
    repositories/      # Data access (base, kb, document, batch, metadata)
  models/              # Pydantic request/response schemas
  routers/v1/          # API endpoint handlers (health, knowledgebases, kb_graph, batch, multi_query, images)
  services/            # Business logic
    rag_service.py     # Init/config/health wrapper (thin)
    kb_manager.py      # Facade: KB CRUD, RAG init, delegates to sub-managers
    document_manager.py  # Document CRUD, upload, processing, VLM pipelines
    query_manager.py     # Query, streaming, context-only, multi-KB merge
    graph_manager.py     # Graph stats, entities, labels, subgraph
    metadata_manager.py  # Metadata field CRUD, doc metadata, filtering
    batch_manager.py     # Batch upload, processing, status tracking
  storage/             # External vector DB adapters
    weaviate_vector.py # Weaviate adapter (requires weaviate-client)
    elastic_vector.py  # Elasticsearch adapter (requires elasticsearch)
    null_graph.py      # No-op graph storage (graph_enabled=false)
  parser/              # Document parsers (hybrid, simple, ppstructure)
  middleware/          # Request ID middleware
tests/
  conftest.py          # Unit test fixtures (MockRAGService, MockKBManager)
  test_*.py            # 16+ unit test files (350+ tests)
  integration/         # 45 integration tests (real RAG + DB, mocked LLM, batch ingestion)
scripts/
  e2e_test.py          # 40-test E2E suite against live server
  pg_schema.sql        # PostgreSQL DDL
docs/
  retrieval-pipeline.md  # Deep-dive: parsing → ingestion → retrieval pipeline
```
