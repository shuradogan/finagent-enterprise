-- FinAgent schema: documents + chunks (pgvector), conversation checkpoints live in
-- langgraph-checkpoint-postgres tables (created by PostgresSaver.setup()).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS documents (
    id           TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    source       TEXT NOT NULL,           -- file path / system of record
    doc_type     TEXT NOT NULL,           -- product_doc | fee_tariff | complaint | policy
    valid_from   DATE,
    metadata     JSONB DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           TEXT PRIMARY KEY,
    document_id  TEXT REFERENCES documents(id) ON DELETE CASCADE,
    ordinal      INT NOT NULL,
    content      TEXT NOT NULL,
    section      TEXT,
    doc_type     TEXT NOT NULL,
    metadata     JSONB DEFAULT '{}'::jsonb,
    embedding    vector(1536),
    content_tsv  tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED
);

-- HNSW index for cosine distance (pgvector >= 0.5)
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (content_tsv);
CREATE INDEX IF NOT EXISTS chunks_doc_type ON chunks (doc_type);

-- Request-level traces (also written to JSONL for offline analysis)
CREATE TABLE IF NOT EXISTS traces (
    id           BIGSERIAL PRIMARY KEY,
    run_id       TEXT,
    session_id   TEXT,
    event        TEXT NOT NULL,
    payload      JSONB NOT NULL,
    created_at   TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS traces_session ON traces (session_id);
