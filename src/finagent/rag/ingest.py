"""Ingest the bundled corpus into the configured vector backend.

    python -m finagent.rag.ingest --backend pgvector
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from finagent.config import DATA_DIR, get_settings
from finagent.rag.chunking import load_corpus
from finagent.rag.embeddings import make_embedder
from finagent.rag.retriever import make_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["memory", "pgvector", "azure_search"], default=None)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    args = ap.parse_args()

    settings = get_settings()
    if args.backend:
        settings = settings.model_copy(update={"vector_backend": args.backend})
    chunks = load_corpus(Path(args.data_dir))
    embedder = make_embedder(settings)
    t0 = time.perf_counter()
    vectors = embedder.embed([c.embed_text for c in chunks])
    t1 = time.perf_counter()
    store = make_store(settings)
    store.upsert(chunks, vectors)
    t2 = time.perf_counter()
    by_type: dict[str, int] = {}
    for c in chunks:
        by_type[c.doc_type] = by_type.get(c.doc_type, 0) + 1
    print(f"backend={store.name} embedder={embedder.name} chunks={len(chunks)} {by_type}")
    print(f"embed={t1 - t0:.2f}s upsert={t2 - t1:.2f}s")


if __name__ == "__main__":
    main()
