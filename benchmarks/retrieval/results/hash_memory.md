Embedding: `hash` (dim=1536) · queries: 32

| config | hit@5 | recall@5 | mrr@10 | ndcg@5 | p50_ms | p95_ms |
|---|---|---|---|---|---|---|
| memory · dense | 1.0 | 0.984 | 0.862 | 0.869 | 0.14 | 0.22 |
| memory · BM25 | 0.969 | 0.969 | 0.911 | 0.908 | 0.15 | 0.47 |
| memory · hybrid (RRF) | 1.0 | 0.984 | 0.898 | 0.904 | 0.31 | 1.03 |
| memory · hybrid + rerank | 1.0 | 0.984 | 0.889 | 0.897 | 2.31 | 2.99 |
