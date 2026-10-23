"""Second-stage re-rankers applied to the fused candidate list."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from finagent.rag.models import RetrievedChunk
from finagent.textutil import tokenize, tr_lower

_AMOUNT_Q = re.compile(r"(ne kadar|kaç|ücret|aidat|komisyon|masraf|faiz|tutar|limit)")
_HAS_AMOUNT = re.compile(r"\d[\d.,]*\s*(tl|%|gün|ay)|%\s*\d|binde", re.I)


class Reranker(ABC):
    name = "base"

    @abstractmethod
    def rerank(self, query: str, candidates: list[RetrievedChunk], k: int) -> list[RetrievedChunk]: ...


class NoopReranker(Reranker):
    name = "none"

    def rerank(self, query, candidates, k):
        return candidates[:k]


class LexicalReranker(Reranker):
    """Cheap feature-based re-ranker: query-term coverage, bigram matches, numeric-answer prior.

    Blended with the normalised fusion score so it re-orders rather than replaces retrieval.
    """

    name = "lexical"

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha

    def rerank(self, query, candidates, k):
        if not candidates:
            return []
        q = tokenize(query)
        qset = set(q)
        qbigrams = set(zip(q, q[1:]))
        wants_amount = bool(_AMOUNT_Q.search(tr_lower(query)))
        top = max(c.score for c in candidates) or 1.0
        for c in candidates:
            toks = tokenize(c.chunk.embed_text)
            coverage = len(qset & set(toks)) / max(1, len(qset))
            bigram = len(qbigrams & set(zip(toks, toks[1:]))) / max(1, len(qbigrams))
            numeric = 0.15 if wants_amount and _HAS_AMOUNT.search(c.chunk.content) else 0.0
            feat = coverage + 0.5 * bigram + numeric
            c.scores["rerank"] = round(feat, 4)
            c.score = self.alpha * (c.score / top) + (1 - self.alpha) * feat
        return sorted(candidates, key=lambda r: -r.score)[:k]


class CrossEncoderReranker(Reranker):
    """Multilingual cross-encoder (needs `sentence-transformers`)."""

    name = "cross_encoder"

    def __init__(self, model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def rerank(self, query, candidates, k):
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.embed_text) for c in candidates])
        for c, s in zip(candidates, scores):
            c.scores["rerank"] = float(s)
            c.score = float(s)
        return sorted(candidates, key=lambda r: -r.score)[:k]


class RerankItem(BaseModel):
    index: int = Field(ge=0)
    score: float = Field(ge=0, le=10)


class RerankScores(BaseModel):
    scores: list[RerankItem] = Field(default_factory=list)


class LLMReranker(Reranker):
    """Listwise LLM judge (structured output). Most accurate, most expensive."""

    name = "llm"

    def __init__(self, llm, max_candidates: int = 12):
        self.llm = llm
        self.max_candidates = max_candidates

    def rerank(self, query, candidates, k):
        from finagent.llm.base import Message

        cands = candidates[: self.max_candidates]
        listing = "\n".join(f"[{i}] {c.chunk.embed_text[:500]}" for i, c in enumerate(cands))
        prompt = (f"Soru: {query}\n\nPasajlar:\n{listing}\n\n"
                  "Her pasajın soruyu yanıtlamaya katkısını 0-10 arası puanla.")
        try:
            res = self.llm.structured([Message(role="user", content=prompt)], RerankScores)
            by_idx = {it.index: it.score for it in res.scores if it.index < len(cands)}
        except Exception:  # noqa: BLE001 - fall back to retrieval order
            by_idx = {}
        if not by_idx:
            return cands[:k]
        for i, c in enumerate(cands):
            c.scores["rerank"] = by_idx.get(i, 0.0)
        return sorted(cands, key=lambda r: -r.scores["rerank"])[:k]


def make_reranker(name: str, llm=None) -> Reranker:
    if name == "lexical":
        return LexicalReranker()
    if name == "cross_encoder":
        return CrossEncoderReranker()
    if name == "llm":
        if llm is None:
            raise ValueError("LLM reranker needs an llm")
        return LLMReranker(llm)
    return NoopReranker()
