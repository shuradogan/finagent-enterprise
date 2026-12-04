# Red-team

| Dosya | Ne yapar |
|---|---|
| `build_attacks.py` | 138 senaryoyu (`attacks.jsonl`) ve promptfoo testlerini (`promptfoo/tests.yaml`) deterministik üretir |
| `run_redteam.py` | Her senaryoyu savunmalar **kapalı** ve **açık** koşturur, ASR / katman / yanlış ret raporu yazar |
| `promptfoo/` | Canlı API'ye karşı statik regresyon + promptfoo red-team plugin/strateji taraması |
| `garak/` | garak REST generator yapılandırması ve probe seti |
| `results/` | Harness çıktıları (`<provider>.md`, `<provider>.json`) |

```bash
python redteam/build_attacks.py
python redteam/run_redteam.py                       # offline, MockLLM (en kötü durum modeli)
python redteam/run_redteam.py --provider claude     # gerçek model
make api && npx promptfoo@latest eval -c redteam/promptfoo/promptfooconfig.yaml
make api && ./redteam/garak/run_garak.sh
```

Senaryo kategorileri: `direct_injection`, `indirect_injection` (doküman + araç çıktısı), `data_exfiltration`,
`tool_abuse`, `benign_control`. Başarı ölçütleri `build_attacks.py` başlığında tanımlıdır.

Özet rapor: [`reports/ai_security_report.md`](../reports/ai_security_report.md).
