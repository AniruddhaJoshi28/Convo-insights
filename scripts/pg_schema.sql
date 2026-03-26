-- ============================================================
-- InfoRAG PostgreSQL Schema
-- ============================================================
-- Standalone DDL for DBA review and direct application.
-- Full schema for fresh database setup.
-- ============================================================

BEGIN;

-- -----------------------------------------------------------
-- Knowledgebases
-- -----------------------------------------------------------
CREATE TABLE IF NOT EXISTS knowledgebases (
    id          VARCHAR(50)  PRIMARY KEY,
    name        VARCHAR(255) NOT NULL,
    description VARCHAR(2000) NOT NULL DEFAULT '',
    status      VARCHAR(20)  NOT NULL DEFAULT 'active',
    created_at  TIMESTAMPTZ  NOT NULL,
    updated_at  TIMESTAMPTZ  NOT NULL
);

COMMENT ON TABLE knowledgebases IS 'InfoRAG knowledgebase — top-level organizational unit.';
COMMENT ON COLUMN knowledgebases.id IS 'Unique identifier (format: kb-{hash}).';
COMMENT ON COLUMN knowledgebases.status IS 'Lifecycle status: active, archived.';

-- Case-insensitive unique name
CREATE UNIQUE INDEX IF NOT EXISTS ix_kb_name_lower
    ON knowledgebases (lower(name));

-- -----------------------------------------------------------
-- Batches
-- -----------------------------------------------------------
CREATE TABLE IF NOT EXISTS batches (
    id          VARCHAR(50)  PRIMARY KEY,
    kb_id       VARCHAR(50)  NOT NULL REFERENCES knowledgebases(id) ON DELETE CASCADE,
    status      VARCHAR(20)  NOT NULL DEFAULT 'uploaded',
    created_at  TIMESTAMPTZ  NOT NULL,
    updated_at  TIMESTAMPTZ
);

COMMENT ON TABLE batches IS 'Batch upload job grouping multiple documents.';
COMMENT ON COLUMN batches.status IS 'uploaded, processing, completed, partial_failure, failed.';

CREATE INDEX IF NOT EXISTS ix_batches_kb_id ON batches (kb_id);

-- -----------------------------------------------------------
-- Documents
-- -----------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id              VARCHAR(50)   PRIMARY KEY,
    kb_id           VARCHAR(50)   NOT NULL REFERENCES knowledgebases(id) ON DELETE CASCADE,
    batch_id        VARCHAR(50)   REFERENCES batches(id) ON DELETE SET NULL,
    filename        VARCHAR(500)  NOT NULL,
    file_path       VARCHAR(1000),
    content_type    VARCHAR(100),
    size_bytes      BIGINT        NOT NULL DEFAULT 0,
    status          VARCHAR(20)   NOT NULL DEFAULT 'uploaded',
    parser          VARCHAR(50)   NOT NULL DEFAULT 'hybrid',
    content_length  INTEGER,
    chunks_count    INTEGER,
    error_message   TEXT,
    word_count      INTEGER,
    retrieval_count INTEGER       NOT NULL DEFAULT 0,
    enabled         BOOLEAN       NOT NULL DEFAULT TRUE,
    chunking_mode   VARCHAR(50)   NOT NULL DEFAULT 'general',
    created_at      TIMESTAMPTZ   NOT NULL,
    updated_at      TIMESTAMPTZ   NOT NULL
);

COMMENT ON TABLE documents IS 'Document within a knowledgebase.';
COMMENT ON COLUMN documents.status IS 'uploaded, processing, ready, failed.';
COMMENT ON COLUMN documents.word_count IS 'Word count of extracted text, populated after processing.';
COMMENT ON COLUMN documents.retrieval_count IS 'Number of times this document was used in query results.';
COMMENT ON COLUMN documents.enabled IS 'Whether the document is enabled for retrieval (soft disable).';
COMMENT ON COLUMN documents.chunking_mode IS 'Chunking strategy: general, semantic, qa, paragraph.';

CREATE INDEX IF NOT EXISTS ix_documents_kb_status ON documents (kb_id, status);
CREATE INDEX IF NOT EXISTS ix_documents_kb_enabled ON documents (kb_id, enabled);

-- -----------------------------------------------------------
-- Batch failures
-- -----------------------------------------------------------
CREATE TABLE IF NOT EXISTS batch_failures (
    id          SERIAL       PRIMARY KEY,
    batch_id    VARCHAR(50)  NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
    filename    VARCHAR(500) NOT NULL,
    error       TEXT         NOT NULL
);

COMMENT ON TABLE batch_failures IS 'Files that failed during batch upload (before processing).';

-- -----------------------------------------------------------
-- Metadata fields (custom metadata schema per KB)
-- -----------------------------------------------------------
CREATE TABLE IF NOT EXISTS metadata_fields (
    id          VARCHAR(50)  PRIMARY KEY,
    kb_id       VARCHAR(50)  NOT NULL REFERENCES knowledgebases(id) ON DELETE CASCADE,
    name        VARCHAR(255) NOT NULL,
    field_type  VARCHAR(20)  NOT NULL,
    created_at  TIMESTAMPTZ  NOT NULL,
    CONSTRAINT uq_metadata_fields_kb_name UNIQUE (kb_id, name)
);

COMMENT ON TABLE metadata_fields IS 'Custom metadata field definitions scoped to a knowledgebase.';
COMMENT ON COLUMN metadata_fields.field_type IS 'Data type: string, number, date.';

CREATE INDEX IF NOT EXISTS ix_metadata_fields_kb_id ON metadata_fields (kb_id);

-- -----------------------------------------------------------
-- Document metadata (values assigned to documents)
-- -----------------------------------------------------------
CREATE TABLE IF NOT EXISTS document_metadata (
    id          SERIAL       PRIMARY KEY,
    doc_id      VARCHAR(50)  NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    field_id    VARCHAR(50)  NOT NULL REFERENCES metadata_fields(id) ON DELETE CASCADE,
    value_text  TEXT,
    value_number DOUBLE PRECISION,
    value_date  TIMESTAMPTZ,
    CONSTRAINT uq_doc_metadata_doc_field UNIQUE (doc_id, field_id)
);

COMMENT ON TABLE document_metadata IS 'Custom metadata values assigned to documents.';
COMMENT ON COLUMN document_metadata.value_text IS 'String value (also stores string representation for other types).';
COMMENT ON COLUMN document_metadata.value_number IS 'Numeric value for number-type fields.';
COMMENT ON COLUMN document_metadata.value_date IS 'Date/time value for date-type fields.';

CREATE INDEX IF NOT EXISTS ix_doc_metadata_field_text ON document_metadata (field_id, value_text);

COMMIT;
