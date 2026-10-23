"""In-process BM25 (Okapi) over the chunk corpus, with a Turkish-aware tokenizer."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi

from finagent.rag.models import Chunk, RetrievedChunk
from finagent.textutil import tokenize


class BM25Index:
    def __init__(self, chunks: Iterable[Chunk], k1: float = 1.4, b: float = 0.6):
        self.chunks = list(chunks)
        # Title/section are indexed too: fee rows are short and the product name lives in `section`.
        corpus = [tokenize(c.embed_text) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus, k1=k1, b=b) if self.chunks else None

    def search(self, query: str, k: int = 20, doc_types: list[str] | None = None) -> list[RetrievedChunk]:
        if self.bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        order = np.argsort(-scores)
        out: list[RetrievedChunk] = []
        for idx in order:
            if scores[idx] <= 0:
                break
            c = self.chunks[idx]
            if doc_types and c.doc_type not in doc_types:
                continue
            out.append(RetrievedChunk(chunk=c, score=float(scores[idx]), scores={"bm25": float(scores[idx])}))
            if len(out) == k:
                break
        return out
