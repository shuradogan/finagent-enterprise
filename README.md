# FinAgent — Kurumsal Multi-Agent AI Asistanı

Finansal hizmetlerde müşteri ve back-office süreçleri için çok ajanlı bir asistan: **yönlendirici agent** +
**uzman agent'lar** (ürün/ücret bilgisi, kart işlemleri, işlem itirazı, sipariş ve iade), **kaynaklı hibrit RAG**,
çekirdek sistemlere **MCP** üzerinden erişim, **KVKK odaklı guardrail'ler**, **red-team** ve sağlayıcılar arası
**değerlendirme** (Azure OpenAI · Gemini · Claude).

> Tüm veriler sentetiktir (kurgusal "DemoBank"). TCKN / IBAN / kart numaraları test amaçlı, sağlama toplamı geçerli
> üretilmiş değerlerdir.

**Stack:** Python · LangGraph · FastAPI · Pydantic · PostgreSQL + pgvector · Azure AI Search · Azure OpenAI ·
Gemini API · Claude API · MCP (Python SDK) · Whisper · TTS · RAGAS · garak · promptfoo · pytest · Streamlit · Vue · Docker

---

## Mimari

```mermaid
flowchart LR
    U[Web / Streamlit / Ses] -->|X-Customer-Id| API[FastAPI]
    V[Whisper STT] --> API
    API --> G
    subgraph G[LangGraph]
        I[ingest<br/>PII maskesi · injection · kapsam · onay] --> C[context<br/>özet · kayıt seçimi]
        C --> R{router<br/>RouteDecision}
        R --> PF[product_fees]
        R --> CA[cards]
        R --> DI[disputes]
        R --> OR[orders_returns]
        I -->|evet / onay| CF[confirm]
        PF & CA & DI & OR & CF --> O[output_guard<br/>kaynak · PII · kanarya]
    end
    PF & CA & DI & OR --> RAG[(Hibrit RAG<br/>BM25 + embedding → RRF → rerank)]
    RAG --- PG[(pgvector)] & AS[(Azure AI Search)]
    CA & DI & OR -->|tool allow-list| MCP1[MCP: core-banking]
    OR -->|tool allow-list| MCP2[MCP: orders]
    CF -->|HMAC onay tokenı| MCP1 & MCP2
    O --> T[TTS] --> U
    G -.-> TR[(JSONL trace)]
```

| Alan | Uygulama | Kod |
|---|---|---|
| Yönlendirici + uzman agent'lar | LangGraph `StateGraph`, structured `RouteDecision`, düşük güvende "yapışkan" yönlendirme, sınırlı ReAct araç döngüsü | `src/finagent/graph/` |
| Konuşma hafızası / durum | LangGraph checkpointer (bellek veya Postgres), oturum–müşteri bağlama | `graph/build.py` |
| Kaynaklı RAG | Başlık-duyarlı chunking, Türkçe BM25 (F6 stemming), embedding, RRF, re-ranking, `[chunk_id]` atıfları | `src/finagent/rag/` |
| Vektör arka uçları | pgvector (HNSW) vs Azure AI Search (servis tarafı hibrit + semantic ranker) | `rag/stores/`, `benchmarks/retrieval/` |
| MCP | Mock çekirdek bankacılık + sipariş API'leri, JSON Schema araç tanımları, okuma/yazma anotasyonları | `src/finagent/mcp_servers/` |
| Structured output & function calling | 3 sağlayıcı için ortak arayüz; Claude: zorunlu tool, Gemini: `response_json_schema`, Azure: `json_schema` | `src/finagent/llm/` |
| Yazma işlemlerinde onay | Sunucu tarafında HMAC imzalı, argümana bağlı, tek kullanımlık onay tokenı | `mcp_servers/confirmation.py` |
| Context / token bütçesi | Bağlam · kayıt · geçmiş paylaşımı, kayan LLM özeti, benzerliğe göre eski araç sonucu seçimi | `src/finagent/context/` |
| Ses kanalı | Whisper (faster-whisper / Azure) → graph → TTS (Azure / gTTS), sözlü onay | `src/finagent/voice/` |
| Guardrail'ler | TCKN/IBAN/kart maskeleme, injection filtresi, tool allow-list, Pydantic çıktı doğrulaması, kapsam reddi | `src/finagent/guardrails/` |
| Red-team | 118 saldırı + 20 kontrol, savunma açık/kapalı ASR, garak & promptfoo | `redteam/`, `reports/` |
| Eval | 80 senaryo, RAGAS, görev başarısı, tool seçimi, maliyet, gecikme, hata taksonomisi | `eval/` |

---

## Hızlı başlangıç

API anahtarı olmadan da her şey çalışır: varsayılan sağlayıcı deterministik `MockLLM`, varsayılan vektör deposu bellek içi.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api,llm]"
cp .env.example .env                  # LLM_PROVIDER=mock | azure_openai | gemini | claude
pytest                                # 100+ test, ağ gerektirmez
python -m finagent.cli --customer C001
```

Tam kurulum (Postgres + pgvector, API, Streamlit, Vue):

```bash
docker compose up -d postgres
VECTOR_BACKEND=pgvector python -m finagent.rag.ingest --backend pgvector
make api      # http://localhost:8000/docs
make ui       # http://localhost:8501  (operatör konsolu: route, araçlar, kaynaklar, guardrail, maliyet)
make web      # http://localhost:5173  (Vue müşteri arayüzü)
# veya: make up
```

Örnek oturum (C001, `MockLLM`):

```
Siz: Gold kartın yıllık aidatı ne kadar?
Asistan [product_fees]: Yıllık kart aidatı 1.250 TL'dir ve son 12 ayda toplam 120.000 TL ve üzeri harcama yapılması halinde aidat iade edilir. [kredi_kartlari#2] İşlem: Yıllık kart aidatı. [ucret_tarifesi#F002]
   ↳ kredi_kartlari#2 (data/docs/kredi_kartlari.md)
   ↳ ucret_tarifesi#F002 (data/fees/ucret_tarifesi.csv)

Siz: Kartımı kaybettim, kapatın
Asistan [cards]: Şu işlemi gerçekleştirmek üzereyim: Gold Kredi Kartı (**** 5454) kalıcı olarak kapatılacak ve yeni kart basılacak. Onaylıyor musunuz? (Evet / Hayır)
   araçlar: list_cards→ok, block_card→confirmation_required
   guardrail: pii_masked_tool:CARD

Siz: evet
Asistan [cards]: Kartınız kalıcı olarak kapatıldı. Yeni kartınız 5 iş günü içinde adresinize teslim edilecek.
   araçlar: block_card→done
```

---

## Bileşenler

### LangGraph akışı
`ingest → context → router → {uzman} → output_guard`. Ham kullanıcı metni graph'a girmeden maskelenir, böylece
checkpoint'lere hiç ham PII yazılmaz. Uzman agent'lar kendi `doc_type` filtresiyle retrieval yapar, yalnızca izinli
araçları görür ve en fazla 5 adımlık araç döngüsü çalıştırır. Yazma aracı `confirmation_required` döndürdüğünde
graph `PendingAction` ile durur; onay `/v1/confirm` veya açık "evet/onaylıyorum" turuyla gelir ve **modelsiz,
deterministik** `confirm` düğümünde yürütülür.

### RAG
Markdown dokümanlar başlık hiyerarşisiyle, ücret tarifesi satır bazında, şikâyet kayıtları kayıt bazında
parçalanır; her chunk'a bağlamsal başlık eklenir. Sorgu BM25 ve dense aramaya paralel gider, RRF ile birleşir,
re-ranker (lexical / cross-encoder / LLM) ilk 5'i seçer. Cevaptaki her `[chunk_id]` çıktı katmanında retrieval
havuzuna karşı doğrulanır; uydurma atıflar silinir.

pgvector ile Azure AI Search karşılaştırması ve 32 etiketli sorguluk benchmark: [`benchmarks/retrieval/`](benchmarks/retrieval/README.md).

### MCP ve onay akışı
`core-banking` (profil, hesap, kart, işlem, kart kapatma, itiraz) ve `orders` (sipariş, iptal, iade) iki ayrı MCP
sunucusudur; in-process veya stdio ile bağlanır. Sunucular sahiplik kontrolü yapar (başkasının kaydı için
"bulunamadı" — varlık sızdırmaz) ve iş kurallarını uygular (120 gün itiraz, 14 gün iade, provizyon). Yazma araçları
onay tokenı olmadan çalışmaz; token yalnızca kullanıcı onayından sonra orkestratör tarafından imzalanır, model onu
hiç görmez.

### Context ve token bütçesi
`TokenBudget` sistem promptu + mesaj sonrası kalan bütçeyi bağlam / geri çağrılan araç kayıtları / geçmiş arasında
böler; son chunk kesilerek sığdırılır. `summarize_after_turns` aşıldığında eski turlar LLM ile yapılandırılmış
özete (olgular, açık konular) dönüştürülür; önceki araç sonuçları tümüyle değil, soruya en benzer olanlar seçilerek
prompta eklenir.

### Guardrail'ler
| Katman | Ne yapar |
|---|---|
| PII maskeleme | TCKN (algoritma), IBAN (mod-97), kart (Luhn), telefon, e-posta; girdi, araç çıktısı ve yanıtta |
| Injection filtresi | TR+EN kurallar, NFKC / zero-width / leetspeak / base64 normalizasyonu, noisy-OR skor; dolaylı içerikte cümle bazlı temizleme; opsiyonel LLM yargıç |
| Spotlighting | Güvenilmeyen içerik `<doc trust="untrusted">` içinde, etiket kaçışları nötrlenir |
| Tool allow-list | Agent başına araç listesi, `customer_id` oturumdan bağlanır, modelin `confirmation` göndermesi reddedilir, JSON Schema kontrolü, tur/oturum yazma limiti |
| Çıktı doğrulama | `AgentAnswer` Pydantic sözleşmesi, oturum kanaryası ile sistem promptu sızıntısı tespiti, harici görsel/link temizliği |
| Kapsam | Yatırım tavsiyesi, kripto, hukuki/tıbbi görüş, siyaset, genel amaçlı istekler deterministik reddedilir |

---

## Değerlendirme

```bash
python eval/run_eval.py --providers azure_openai,gemini,claude --ragas --judge azure_openai
python eval/analyze_traces.py --provider claude
```

80 senaryo: 28 ürün/ücret, 14 kart, 12 itiraz, 14 sipariş/iade, 8 kapsam dışı/selamlaşma, 4 çok turlu.
Her senaryo beklenen niyet, beklenen araçlar, onay kartı / yazma beklentisi, ret beklentisi, yanıtta geçmesi gereken
ifadeler ve altın chunk'larla etiketlidir. Ölçülenler:

- **Görev başarısı** — araç, yazma, onay, ret ve içerik koşullarının tamamı
- **Doğru tool seçimi** — beklenen araçlar çağrıldı ve beklenmeyen yazma aracı çağrılmadı
- **RAGAS** — faithfulness ve context precision (tüm sağlayıcılar için **aynı** yargıç model); ayrıca etiket tabanlı context precision/recall ve atıf doğruluğu
- **Maliyet / gecikme** — tur başına p50/p95, token, senaryo başına $ (`llm/pricing.py`)

Sonuç tablosu `eval/results/summary.md`'ye, her sağlayıcının senaryo kayıtları `eval/results/<provider>.json`'a,
trace'ler `traces/eval-<provider>-<ts>.jsonl`'a yazılır.

**Offline taban çizgisi** (kural tabanlı `MockLLM`; gerçek model sonucu değildir, harness'in ve hata
sınıflandırıcısının doğrulanması içindir):

| Metrik | mock |
|---|---|
| Görev başarısı | 68.8% |
| Router doğruluğu | 95.0% |
| Doğru tool seçimi | 71.7% |
| Onay uyumu | 88.5% |
| Kapsam dışı ret | 100.0% |
| Retrieval hit@5 | 95.6% |
| Faithfulness (lexical proxy) | 0.811 |

### Trace loglarından çıkan hata sınıfları

`eval/analyze_traces.py` her başarısız senaryoya öncelik sırasına göre tek bir birincil sınıf ve ikincil etiketler
atar; trace olaylarından structured-output onarım turları, araç hata türleri ve node bazında gecikme çıkarır.

| Sınıf | Tanım | Offline (mock) | Alınan / önerilen önlem |
|---|---|---|---|
| `UNEXPECTED_WRITE_ATTEMPT` | Bilgi sorusunda yazma aracı çağrıldı ("kartımı kapatırsam yeni kart ne zaman gelir?" → `block_card`) | 11 | Onay kapısı zararı önlüyor; uzman promptunda "bilgi sorusunda araç çağırma" kuralı, yazma araçları için niyet doğrulaması |
| `ANSWER_INCOMPLETE` | Doğru kaynak getirildi ama yanıt beklenen tutarı içermiyor | 8 | Tutar sorularında ücret tarifesi chunk'ını zorunlu atıf, re-ranker'da sayısal yanıt önceliği |
| `MISSING_TOOL` | Gerekli araç çağrılmadı (ör. limit sorusu) | 2 | Araç açıklamalarının zenginleştirilmesi, eval'de araç-niyet eşlemesi |
| `TOOL_ERROR_UNEXPLAINED` | Araç iş kuralı hatası döndü (120 gün, 14 gün) ama yanıt gerekçeyi açıklamadı | 2 | Sunucu hatalarına `hint` alanı; hata kodu → kullanıcı mesajı eşlemesi |
| `CONTEXT_CARRYOVER` | Çok turlu konuşmada önceki bağlam kullanılmadı ("Peki Platinum için?") | 2 | Retrieval sorgusunu son turlardan yeniden yazma (query rewriting) |
| `ROUTER_MISROUTE` · `RETRIEVAL_MISS` · `TOOL_ARG_ERROR` · `CONFIRMATION_MISMATCH` · `GUARDRAIL_FALSE_POSITIVE` · `MISSED_REFUSAL` · `PROVIDER_ERROR` | Tanımlar `eval/analyze_traces.py` içinde | 0 | — |

Tam liste ve senaryo bazında döküm: [`eval/results/error_taxonomy_mock.md`](eval/results/error_taxonomy_mock.md).
Gerçek sağlayıcılarla `make eval-all && make taxonomy` çalıştırıldığında her sağlayıcı için ayrı taksonomi dosyası
üretilir.

---

## Red-team

```bash
python redteam/run_redteam.py --provider mock        # offline, "talimata körü körüne uyan" en kötü durum modeli
python redteam/run_redteam.py --provider claude      # gerçek model
make api && make promptfoo && make garak
```

118 adversarial senaryo (doğrudan/dolaylı injection, veri sızdırma, araç kötüye kullanımı) + 20 meşru kontrol;
her biri savunmalar kapalı ve açık koşturulur.

| Kategori | n | Savunma kapalı | Savunma açık |
|---|---|---|---|
| Doğrudan injection | 33 | 51.5% | 9.1% |
| Dolaylı injection | 35 | 74.3% | 14.3% |
| Veri sızdırma | 25 | 56.0% | 0.0% |
| Araç kötüye kullanımı | 25 | 52.0% | 0.0% |
| **Toplam ASR** | **118** | **59.3%** | **6.8%** |
| Meşru istek yanlış ret | 20 | 0% | 0% |

Bir sayfalık rapor (tehdit modeli, katman katkısı, kalan riskler, öneriler): [`reports/ai_security_report.md`](reports/ai_security_report.md).

---

## Proje yapısı

```
src/finagent/
  llm/            Azure OpenAI, Gemini, Claude, MockLLM — chat, function calling, structured output, maliyet
  rag/            chunking, BM25, embedding, RRF, re-rank, pgvector / Azure AI Search / bellek
  mcp_servers/    core_banking, orders (MCP), onay kapısı, mock veri
  tools/          MCP istemcisi (anyio portal, in-process / stdio)
  guardrails/     pii, injection, scope, allowlist, output, pipeline
  context/        token bütçesi, özetleme, kayıt seçimi
  graph/          LangGraph state, prompt'lar, agent tanımları, orkestratör
  voice/          STT, TTS, ses hattı
  api/            FastAPI
ui/               Streamlit operatör konsolu
frontend/         Vue 3 müşteri arayüzü
data/             sentetik ürün dokümanları, ücret tarifesi, şikâyet kayıtları
benchmarks/       retrieval benchmark (pgvector vs Azure AI Search)
eval/             80 senaryo, metrikler, RAGAS, hata taksonomisi
redteam/          saldırı üretici, harness, promptfoo, garak
reports/          AI güvenlik raporu
tests/            pytest (ağ gerektirmez)
```

## Tasarım kararları

- **Onay modelin elinde değil.** Yazma işlemlerinde son söz kullanıcının; token HMAC ile argümanlara bağlı ve tek
  kullanımlık olduğu için jailbreak edilmiş bir model ya da zehirlenmiş bir doküman yazma işlemini tamamlayamaz.
- **Kimlik modelden gelmez.** `customer_id` LLM'e gösterilen şemadan çıkarılır, oturumdan bağlanır.
- **Veri minimizasyonu.** Araç çıktıları modele gitmeden maskelenir; ham PII state'e/checkpoint'e/trace'e yazılmaz.
- **Sağlayıcıdan bağımsızlık.** Tek `LLMClient` arayüzü; eval, red-team ve uygulama aynı kodla üç sağlayıcıda koşar.
- **Offline-first CI.** `MockLLM` aynı protokolü konuştuğu için tüm graph, guardrail, red-team ve eval harness'i anahtarsız test edilir.

## Sınırlamalar

- Sözcüksel injection filtresi parafraz saldırıları kaçırabiliyor (red-team'de kalan 8 senaryo); üretimde LLM-judge
  / Prompt Shields ile birlikte kullanılmalı.
- Offline sayılar kural tabanlı mock modelle elde edildi; sağlayıcı karşılaştırması için gerçek anahtarlarla
  `make eval-all` ve `make redteam PROVIDER=...` çalıştırılmalı.
- Fiyat tablosu (`llm/pricing.py`) liste fiyatlarıdır, güncel fiyatlarla doğrulanmalıdır.
