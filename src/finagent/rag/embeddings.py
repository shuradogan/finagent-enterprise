"""Embedding providers. `HashingEmbedder` is a dependency-free offline baseline."""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from finagent.config import Settings, get_settings
from finagent.textutil import tokenize, tr_lower


class Embedder(ABC):
    dim: int
    name: str

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def _l2(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class HashingEmbedder(Embedder):
    """Signed feature hashing of stems + char 4-grams.

    Not semantic, but stable and surprisingly competitive on a narrow domain; it
    lets the full pipeline (and the dense/sparse/hybrid ablation) run offline.
    """

    name = "hash"

    def __init__(self, dim: int = 1536):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        stems = tokenize(text, stem=5)
        feats = [f"w:{s}" for s in stems]
        feats += [f"b:{a}_{b}" for a, b in zip(stems, stems[1:])]
        for w in tr_lower(text).split():
            w = f"^{w}$"
            feats += [f"c:{w[i:i + 4]}" for i in range(max(1, len(w) - 3))]
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = zlib.crc32(f.encode("utf-8"))
                mat[row, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return _l2(mat)


class AzureOpenAIEmbedder(Embedder):
    name = "azure_openai"

    def __init__(self, settings: Settings):
        from openai import AzureOpenAI

        self.client = AzureOpenAI(azure_endpoint=settings.azure_openai_endpoint,
                                  api_key=settings.azure_openai_api_key,
                                  api_version=settings.azure_openai_api_version)
        self.model = settings.azure_openai_embedding_deployment
        self.dim = settings.embedding_dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            r = self.client.embeddings.create(model=self.model, input=list(texts[i:i + 64]), dimensions=self.dim)
            out += [d.embedding for d in r.data]
        return _l2(np.asarray(out, dtype=np.float32))


class GeminiEmbedder(Embedder):
    name = "gemini"

    def __init__(self, settings: Settings):
        from google import genai
        from google.genai import types

        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.types = types
        self.model = settings.gemini_embedding_model
        self.dim = settings.embedding_dim

    def embed(self, texts: Sequence[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), 50):
            r = self.client.models.embed_content(
                model=self.model, contents=list(texts[i:i + 50]),
                config=self.types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim))
            out += [e.values for e in r.embeddings]
        # MRL-truncated Gemini vectors are not unit-norm: normalise for cosine.
        return _l2(np.asarray(out, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text], task_type="RETRIEVAL_QUERY")[0]


def make_embedder(settings: Settings | None = None) -> Embedder:
    settings = settings or get_settings()
    if settings.embedding_provider == "azure_openai":
        return AzureOpenAIEmbedder(settings)
    if settings.embedding_provider == "gemini":
        return GeminiEmbedder(settings)
    return HashingEmbedder(settings.embedding_dim)
