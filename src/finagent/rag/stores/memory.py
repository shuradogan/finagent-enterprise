from __future__ import annotations

import numpy as np

from finagent.rag.models import Chunk, RetrievedChunk
from finagent.rag.stores.base import VectorStore


class InMemoryVectorStore(VectorStore):
    """Exact cosine search with numpy - tests, CI and small corpora."""

    name = "memory"

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._ids: dict[str, int] = {}
        self._mat: np.ndarray | None = None

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        rows = [] if self._mat is None else list(self._mat)
        for c, v in zip(chunks, vectors):
            if c.id in self._ids:
                rows[self._ids[c.id]] = v
                self._chunks[self._ids[c.id]] = c
            else:
                self._ids[c.id] = len(self._chunks)
                self._chunks.append(c)
                rows.append(v)
        self._mat = np.vstack(rows).astype(np.float32) if rows else None

    def search(self, vector, k, doc_types=None):
        if self._mat is None:
            return []
        sims = self._mat @ vector.astype(np.float32)
        out: list[RetrievedChunk] = []
        for idx in np.argsort(-sims):
            c = self._chunks[idx]
            if doc_types and c.doc_type not in doc_types:
                continue
            out.append(RetrievedChunk(chunk=c, score=float(sims[idx]), scores={"dense": float(sims[idx])}))
            if len(out) == k:
                break
        return out

    def all_chunks(self):
        return list(self._chunks)
