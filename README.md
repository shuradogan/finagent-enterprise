# FinAgent — Kurumsal Multi-Agent AI Asistanı

Finansal hizmetlerde müşteri ve back-office süreçleri için çok ajanlı (multi-agent) bir asistan.
Hedef kapsam: yönlendirici agent + uzman agent'lar, kaynaklı RAG, MCP üzerinden çekirdek sistem
entegrasyonu, guardrail'ler, red-team ve sağlayıcılar arası değerlendirme.

> Durum: iskelet. Ayrıntılar ilerleyen commit'lerde eklenecek.

## Hızlı başlangıç

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
docker compose up -d postgres   # pgvector
pytest
```
