"""Hybrid retriever: BM25 + dense -> RRF -> re-rank -> top-k with citations."""

from __future__ import annotations

import time
from typing import Literal

from finagent.config import DATA_DIR, Settings, get_settings
from finagent.rag.bm25 import BM25Index
from finagent.rag.chunking import load_corpus
from finagent.rag.embeddings import Embedder, make_embedder
from finagent.rag.hybrid import reciprocal_rank_fusion
from finagent.rag.models import Chunk, RetrievedChunk
from finagent.rag.rerank import NoopReranker, Reranker, make_reranker
from finagent.rag.stores.base import VectorStore
from finagent.rag.stores.memory import InMemoryVectorStore

Mode = Literal["dense", "sparse", "hybrid"]


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder, reranker: Reranker | None = None, *,
                 mode: Mode = "hybrid", k_dense: int = 20, k_sparse: int = 20, k_final: int = 5,
                 rrf_k: int = 60, weights: tuple[float, float] = (1.0, 1.0)):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker or NoopReranker()
        self.mode = mode
        self.k_dense, self.k_sparse, self.k_final = k_dense, k_sparse, k_final
        self.rrf_k = rrf_k
        self.weights = list(weights)
        self.bm25 = BM25Index(store.all_chunks()) if mode != "dense" and not store.native_hybrid else None
        self.last_latency_ms = 0.0

    def add_chunks(self, chunks: list[Chunk]) -> None:
        self.store.upsert(chunks, self.embedder.embed([c.embed_text for c in chunks]))
        if self.bm25 is not None:
            self.bm25 = BM25Index(self.store.all_chunks())

    def candidates(self, query: str, doc_types: list[str] | None = None) -> list[RetrievedChunk]:
        if self.store.native_hybrid and self.mode == "hybrid":
            return self.store.hybrid_search(query, self.embedder.embed_query(query), self.k_dense, doc_types)
        lists: list[list[RetrievedChunk]] = []
        names: list[str] = []
        if self.mode in ("dense", "hybrid"):
            lists.append(self.store.search(self.embedder.embed_query(query), self.k_dense, doc_types))
            names.append("dense")
        if self.mode in ("sparse", "hybrid") and self.bm25 is not None:
            lists.append(self.bm25.search(query, self.k_sparse, doc_types))
            names.append("bm25")
        if len(lists) == 1:
            return lists[0]
        return reciprocal_rank_fusion(lists, k=self.rrf_k, weights=self.weights, names=names)

    def retrieve(self, query: str, k: int | None = None, doc_types: list[str] | None = None) -> list[RetrievedChunk]:
        start = time.perf_counter()
        cands = self.candidates(query, doc_types)
        out = self.reranker.rerank(query, cands, k or self.k_final)
        self.last_latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return out


def make_store(settings: Settings) -> VectorStore:
    if settings.vector_backend == "pgvector":
        from finagent.rag.stores.pgvector import PgVectorStore

        return PgVectorStore(settings.database_url)
    if settings.vector_backend == "azure_search":
        from finagent.rag.stores.azure_search import AzureSearchStore

        return AzureSearchStore(settings.azure_search_endpoint, settings.azure_search_api_key,
                                settings.azure_search_index, settings.embedding_dim,
                                semantic=settings.azure_search_semantic)
    return InMemoryVectorStore()


def build_retriever(settings: Settings | None = None, *, llm=None, mode: Mode = "hybrid",
                    reranker: str | None = None, chunks: list[Chunk] | None = None) -> HybridRetriever:
    """Factory. The in-memory backend indexes the bundled corpus on the fly."""
    settings = settings or get_settings()
    embedder = make_embedder(settings)
    store = make_store(settings)
    if isinstance(store, InMemoryVectorStore):
        chunks = chunks if chunks is not None else load_corpus(DATA_DIR)
        store.upsert(chunks, embedder.embed([c.embed_text for c in chunks]))
    return HybridRetriever(
        store, embedder, make_reranker(reranker or settings.reranker, llm=llm), mode=mode,
        k_dense=settings.retrieval_k_dense, k_sparse=settings.retrieval_k_sparse,
        k_final=settings.retrieval_k_final,
    )
