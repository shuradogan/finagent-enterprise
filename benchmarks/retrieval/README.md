# Retrieval benchmark — pgvector vs Azure AI Search

32 etiketli sorgu (`qrels.jsonl`), her biri için 1-2 ilgili chunk. Sorgular doküman cümlelerinin
birebir kopyası değil; parafraz ve gündelik dil ("ürün kırık geldi", "gece para gönderebilir miyim")
kullanılarak hem lexical hem semantik eşleşme ölçülüyor.

## Karşılaştırılan konfigürasyonlar

| Backend | Sparse | Dense | Füzyon | Re-rank |
|---|---|---|---|---|
| pgvector | uygulama içi BM25 (Türkçe tokenizer) | HNSW cosine | RRF (k=60) | lexical / cross-encoder / LLM |
| Azure AI Search | BM25 (`tr.microsoft` analyzer) | HNSW cosine | servis tarafı RRF | semantic ranker |

`memory` backend'i pgvector ile **aynı pipeline**'ı kullanır (yalnızca ANN yerine exact cosine),
bu yüzden CI'da pgvector satırlarının üst sınırı olarak çalışır.

## Çalıştırma

```bash
# offline (hashing embedder, in-memory)
python benchmarks/retrieval/compare_backends.py

# gerçek embedding + iki backend
EMBEDDING_PROVIDER=azure_openai python -m finagent.rag.ingest --backend pgvector
EMBEDDING_PROVIDER=azure_openai python -m finagent.rag.ingest --backend azure_search
EMBEDDING_PROVIDER=azure_openai python benchmarks/retrieval/compare_backends.py --backends pgvector,azure_search
```

Sonuçlar `results/<embedder>_<backends>.md|json` olarak yazılır.

## Offline sonuç (hashing embedder)

Bkz. [`results/hash_memory.md`](results/hash_memory.md). Bu küçük ve dar alanlı korpusta
char-4gram hashing embedder bile yüksek recall veriyor. BM25 yalnızca q20'yi ("harcamaya itiraz
için son gün" — dokümanda "itiraz süresi") ilk 5'te kaçırıyor; hibrit arama bu sorguyu 4. sıraya
taşıyor ve dense aramanın sıralama hatalarını (ör. q13 4. → 1. sıra) düzeltiyor (MRR 0.862 → 0.898). Lexical re-ranker bu korpusta kazanç sağlamıyor; asıl katkısını
gerçek embedding'lerle ve daha büyük aday kümelerinde göstermesi bekleniyor.

## Gözlemler / karar notları

- **Operasyon**: pgvector mevcut PostgreSQL içinde, transaction ve RLS ile birlikte yaşıyor;
  Azure AI Search ayrı bir servis ama analyzer, semantic ranker ve ölçekleme hazır geliyor.
- **Türkçe**: uygulama içi BM25'te F6 prefix stemming, Azure tarafında `tr.microsoft`
  analyzer kullanılıyor. İkisi de "kartımın / kartınızı / kartlar" varyasyonlarını eşliyor.
- **Filtreleme**: her iki backend'de `doc_type` filtresi (ör. yalnızca `fee_tariff`) uzman
  agent'ların kendi alanına ait kaynaklarda arama yapmasını sağlıyor.
