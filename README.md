# FinAgent — Kurumsal Multi-Agent AI Asistanı

Finansal hizmetlerde müşteri ve back-office süreçleri için çok ajanlı (multi-agent) bir asistan.
Hedef kapsam: yönlendirici agent + uzman agent'lar, kaynaklı RAG, MCP üzerinden çekirdek sistem
entegrasyonu, guardrail'ler, red-team ve sağlayıcılar arası değerlendirme.

> Durum: RAG, MCP, guardrail'ler, LangGraph akışı, API, Streamlit/Vue arayüzleri ve sesli kanal hazır. Red-team ve eval devam ediyor.

## Hızlı başlangıç

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
docker compose up -d postgres   # pgvector
pytest
```

## Servisler

```bash
make api    # FastAPI  -> http://localhost:8000/docs
make ui     # Streamlit operatör konsolu -> http://localhost:8501
make web    # Vue müşteri arayüzü -> http://localhost:5173
make up     # hepsi docker compose ile
```
