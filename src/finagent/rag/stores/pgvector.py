"""PostgreSQL + pgvector store (HNSW, cosine). Schema: db/init.sql."""

from __future__ import annotations

import json

import numpy as np

from finagent.rag.models import Chunk, RetrievedChunk
from finagent.rag.stores.base import VectorStore


class PgVectorStore(VectorStore):
    name = "pgvector"

    def __init__(self, dsn: str, ef_search: int = 80):
        import psycopg
        from pgvector.psycopg import register_vector

        self.conn = psycopg.connect(dsn, autocommit=True)
        register_vector(self.conn)
        self.ef_search = ef_search

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            docs = {c.doc_id: c for c in chunks}
            for doc_id, c in docs.items():
                cur.execute(
                    """INSERT INTO documents (id, title, source, doc_type, metadata)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, source = EXCLUDED.source""",
                    (doc_id, c.title, c.source, c.doc_type, json.dumps({})),
                )
            cur.executemany(
                """INSERT INTO chunks (id, document_id, ordinal, content, section, doc_type, metadata, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE
                   SET content = EXCLUDED.content, section = EXCLUDED.section,
                       metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding""",
                [(c.id, c.doc_id, i, c.content, c.section, c.doc_type,
                  json.dumps({**c.metadata, "title": c.title, "source": c.source}, ensure_ascii=False), v)
                 for i, (c, v) in enumerate(zip(chunks, vectors))],
            )

    @staticmethod
    def _row_to_chunk(row) -> Chunk:
        cid, doc_id, content, section, doc_type, meta = row[:6]
        meta = dict(meta or {})
        return Chunk(id=cid, doc_id=doc_id, content=content, section=section or "", doc_type=doc_type,
                     title=meta.pop("title", doc_id), source=meta.pop("source", ""), metadata=meta)

    def search(self, vector, k, doc_types=None):
        sql = ("SELECT id, document_id, content, section, doc_type, metadata, 1 - (embedding <=> %s) AS sim "
               "FROM chunks {where} ORDER BY embedding <=> %s LIMIT %s")
        params: list = [vector]
        where = ""
        if doc_types:
            where = "WHERE doc_type = ANY(%s)"
            params.append(doc_types)
        params += [vector, k]
        with self.conn.cursor() as cur:
            cur.execute(f"SET hnsw.ef_search = {int(self.ef_search)}")
            cur.execute(sql.format(where=where), params)
            rows = cur.fetchall()
        return [RetrievedChunk(chunk=self._row_to_chunk(r), score=float(r[6]), scores={"dense": float(r[6])})
                for r in rows]

    def all_chunks(self):
        with self.conn.cursor() as cur:
            cur.execute("SELECT id, document_id, content, section, doc_type, metadata FROM chunks ORDER BY id")
            return [self._row_to_chunk(r) for r in cur.fetchall()]
