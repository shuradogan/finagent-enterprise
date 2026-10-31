"""Retrieval benchmark: dense vs BM25 vs hybrid (+rerank), and pgvector vs Azure AI Search.

    python benchmarks/retrieval/compare_backends.py                      # offline (memory)
    python benchmarks/retrieval/compare_backends.py --backends memory,pgvector,azure_search

Metrics on benchmarks/retrieval/qrels.jsonl:
  hit@5   - at least one relevant chunk in top 5
  recall@5 - fraction of relevant chunks found in top 5
  mrr@10  - reciprocal rank of the first relevant chunk
  ndcg@5  - binary-relevance nDCG
  p50/p95 - retrieval latency (ms), embedding call included
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from finagent.config import get_settings
from finagent.rag.retriever import build_retriever

HERE = Path(__file__).parent


@dataclass
class Config:
    name: str
    backend: str
    mode: str
    reranker: str


def configs_for(backend: str) -> list[Config]:
    if backend == "azure_search":
        return [Config("azure_search · vector", backend, "dense", "none"),
                Config("azure_search · hybrid (RRF)", backend, "hybrid", "none")]
    return [Config(f"{backend} · dense", backend, "dense", "none"),
            Config(f"{backend} · BM25", backend, "sparse", "none"),
            Config(f"{backend} · hybrid (RRF)", backend, "hybrid", "none"),
            Config(f"{backend} · hybrid + rerank", backend, "hybrid", "lexical")]


def dcg(rels: list[int]) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def evaluate(cfg: Config, qrels: list[dict], semantic: bool | None = None) -> dict:
    settings = get_settings().model_copy(update={"vector_backend": cfg.backend})
    if semantic is not None:
        settings = settings.model_copy(update={"azure_search_semantic": semantic})
    retriever = build_retriever(settings, mode=cfg.mode, reranker=cfg.reranker)
    hits, recalls, rrs, ndcgs, lat = [], [], [], [], []
    for q in qrels:
        rel = set(q["relevant"])
        t0 = time.perf_counter()
        ids = [r.chunk.id for r in retriever.retrieve(q["query"], k=10)]
        lat.append((time.perf_counter() - t0) * 1000)
        top5 = ids[:5]
        hits.append(1.0 if rel & set(top5) else 0.0)
        recalls.append(len(rel & set(top5)) / len(rel))
        first = next((i for i, x in enumerate(ids) if x in rel), None)
        rrs.append(1 / (first + 1) if first is not None else 0.0)
        ideal = dcg([1] * min(5, len(rel)))
        ndcgs.append(dcg([1 if x in rel else 0 for x in top5]) / ideal)
    lat.sort()
    return {
        "config": cfg.name, "n": len(qrels),
        "hit@5": round(statistics.mean(hits), 3), "recall@5": round(statistics.mean(recalls), 3),
        "mrr@10": round(statistics.mean(rrs), 3), "ndcg@5": round(statistics.mean(ndcgs), 3),
        "p50_ms": round(lat[len(lat) // 2], 2), "p95_ms": round(lat[int(len(lat) * 0.95) - 1], 2),
    }


def to_markdown(rows: list[dict]) -> str:
    cols = ["config", "hit@5", "recall@5", "mrr@10", "ndcg@5", "p50_ms", "p95_ms"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="memory")
    ap.add_argument("--qrels", default=str(HERE / "qrels.jsonl"))
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    qrels = [json.loads(line) for line in Path(args.qrels).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict] = []
    for backend in args.backends.split(","):
        for cfg in configs_for(backend.strip()):
            rows.append(evaluate(cfg, qrels))
        if backend.strip() == "azure_search":
            sem = evaluate(Config("azure_search · hybrid + semantic ranker", "azure_search", "hybrid", "none"),
                           qrels, semantic=True)
            rows.append(sem)

    settings = get_settings()
    md = (f"Embedding: `{settings.embedding_provider}` (dim={settings.embedding_dim}) · "
          f"queries: {len(qrels)}\n\n" + to_markdown(rows))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{settings.embedding_provider}_{'-'.join(b.strip() for b in args.backends.split(','))}"
    (out / f"{tag}.md").write_text(md + "\n", encoding="utf-8")
    (out / f"{tag}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
