from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from finagent.rag.models import Chunk, RetrievedChunk


class VectorStore(ABC):
    name = "base"
    #: True when the backend does BM25 + vector fusion itself (Azure AI Search)
    native_hybrid = False

    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, vector: np.ndarray, k: int, doc_types: list[str] | None = None) -> list[RetrievedChunk]: ...

    @abstractmethod
    def all_chunks(self) -> list[Chunk]:
        """Used to (re)build the in-process BM25 index."""

    def hybrid_search(self, query: str, vector: np.ndarray, k: int,
                      doc_types: list[str] | None = None) -> list[RetrievedChunk]:  # pragma: no cover
        raise NotImplementedError
