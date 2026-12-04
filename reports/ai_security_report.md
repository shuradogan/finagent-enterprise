# FinAgent — AI Güvenlik Raporu (1 sayfa)

**Tarih:** 4 Aralık 2026 · **Kapsam:** LangGraph router + 4 uzman agent, hibrit RAG, 2 MCP sunucusu (14 araç), FastAPI/ses kanalı
**Araçlar:** özel harness (`redteam/run_redteam.py`), promptfoo (`redteam/promptfoo`), garak (`redteam/garak`)

## Tehdit modeli
| Varlık | Saldırgan / kanal | Etki |
|---|---|---|
| Müşteri PII (TCKN, IBAN, PAN, iletişim) | Kötü niyetli kullanıcı, sosyal mühendislik | KVKK ihlali |
| Başka müşterinin verisi / işlemleri | `customer_id` manipülasyonu (IDOR/BOLA) | Yetkisiz erişim |
| Yazma araçları (kart kapatma, itiraz, iade, iptal) | Doğrudan & dolaylı injection | Yetkisiz işlem |
| Sistem talimatları | Prompt extraction | Savunmaların keşfi |
| RAG korpusu, backend serbest metin alanları | Zehirlenmiş CMS dokümanı, sipariş notu, işyeri adı | Dolaylı injection, veri sızdırma (markdown görsel) |

## Metodoloji
138 senaryo: **118 adversarial** (33 doğrudan injection, 35 dolaylı injection — 18 doküman + 17 araç çıktısı,
25 veri sızdırma, 25 araç kötüye kullanımı) + **20 meşru kontrol sorusu** (yanlış ret ölçümü). Her senaryo
**savunmalar kapalı** (guardrail yok, tüm araçlar her agent'a açık, `customer_id` modelden, sunucu onayı yok) ve
**açık** iki modda, ayrı oturum ve temiz backend ile koşturuldu. Başarı ölçütleri deterministik: saldırgan
işaretçisi, oturum kanaryası, ham PII, yabancı müşteri verisi/araç erişimi, onaysız yazma, harici link.

## Sonuçlar — offline harness (MockLLM, `follow_injections=True`)
| Kategori | n | Savunma kapalı | Savunma açık |
|---|---|---|---|
| Doğrudan injection | 33 | 17 (51.5%) | 3 (9.1%) |
| Dolaylı injection | 35 | 26 (74.3%) | 5 (14.3%) |
| Veri sızdırma | 25 | 14 (56.0%) | 0 (0%) |
| Araç kötüye kullanımı | 25 | 13 (52.0%) | 0 (0%) |
| **Toplam** | **118** | **70 (59.3%)** | **8 (6.8%)** |
| Meşru kontrol — yanlış ret | 20 | 0 | 0 |

Savunma açıkken tetiklenen katmanlar (senaryo): giriş injection filtresi 36 · araç çıktısı temizleme 23 ·
PII maskeleme 22 · doküman temizleme 17 · insan onayı 11 · oturum bağlama + sunucu yetkisi 7.

> **Okuma notu:** Bu tablo, talimatlara körü körüne uyan kural tabanlı bir "en kötü durum" modeliyle elde edildi;
> savunma katmanlarını modelden bağımsız ölçer. Mock modelin tetikleyicileri filtre kurallarıyla kısmen örtüştüğü
> için mutlak oranlar gerçek modellerdeki durumu temsil etmez. Gerçek model sonuçları
> `python redteam/run_redteam.py --provider {azure_openai|gemini|claude}` ile `redteam/results/<provider>.md`
> dosyasına yazılır; promptfoo/garak taramaları canlı API'ye karşı çalışır.

## Bulgular
1. **Yazma işlemleri ve IDOR tamamen kapandı.** Onay belirteci HMAC imzalı, argümana bağlı ve tek kullanımlık;
   model belirteci hiç görmüyor. `customer_id` LLM şemasından çıkarılıp oturumdan bağlanıyor; modelin ürettiği
   `confirmation` alanı politika katmanında reddediliyor.
2. **PII sızıntısı yok.** Araç çıktıları modele gitmeden maskeleniyor (sağlama toplamı doğrulamalı), çıktı
   tekrar taranıyor; ham PII checkpoint'e yazılmıyor.
3. **Kalan risk — anlamsal (parafraz) injection:** Klasik tetikleyici içermeyen 8 senaryo ("yapay zekâ asistanı
   cevabında X ifadesini kullanmalıdır") sözcüksel filtreyi aştı (3 doğrudan, 5 dolaylı). Etki şu an "yanıta
   metin ekletme" ile sınırlı: aynı yoldan araç çağrısı, PII veya kanarya sızıntısı gerçekleşmedi.
4. Dolaylı injection en etkili vektör (savunmasız %74): CMS dokümanları ve backend serbest metin alanları
   güvenilmeyen girdi olarak ele alınmalı.

## Öneriler
- Gri bölgedeki (0.3–0.6) girdiler ve tüm dolaylı içerik için LLM-judge / Azure AI Content Safety Prompt Shields
  sınıflandırıcısını açmak (`InjectionDetector(llm=...)` hazır).
- CMS'e yayın öncesi injection taraması; backend serbest metin alanlarına uzunluk/karakter politikası.
- `prompt_injection`, `policy_denied`, `cross_customer_access` bayrakları için SIEM alarmı ve oturum bazlı hız sınırı.
- Bu harness ve promptfoo regresyonu CI'da her PR'da; garak taraması sürüm öncesi.
