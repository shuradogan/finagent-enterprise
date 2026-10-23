"""Rank fusion for hybrid (sparse + dense) retrieval."""

from __future__ import annotations

from finagent.rag.models import RetrievedChunk


def reciprocal_rank_fusion(result_lists: list[list[RetrievedChunk]], k: int = 60,
                           weights: list[float] | None = None, names: list[str] | None = None) -> list[RetrievedChunk]:
    """RRF: score(d) = sum_i w_i / (k + rank_i(d)).

    Rank-based, so BM25 scores and cosine similarities never need calibrating
    against each other - the main reason it is the default fusion here.
    """
    weights = weights or [1.0] * len(result_lists)
    names = names or [f"list{i}" for i in range(len(result_lists))]
    fused: dict[str, RetrievedChunk] = {}
    for results, w, name in zip(result_lists, weights, names):
        for rank, rc in enumerate(results, start=1):
            entry = fused.get(rc.chunk.id)
            if entry is None:
                entry = RetrievedChunk(chunk=rc.chunk, score=0.0, scores={})
                fused[rc.chunk.id] = entry
            entry.score += w / (k + rank)
            entry.scores.update(rc.scores)
            entry.scores[f"rank_{name}"] = rank
    out = sorted(fused.values(), key=lambda r: -r.score)
    for r in out:
        r.scores["rrf"] = round(r.score, 6)
    return out
