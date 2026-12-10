# Eval

| Dosya | Ne yapar |
|---|---|
| `build_scenarios.py` | 80 etiketli senaryoyu `scenarios.yaml`'a yazar |
| `run_eval.py` | Sağlayıcı(lar) üzerinde senaryoları koşturur, `results/<provider>.json` ve `results/summary.md` üretir |
| `metrics.py` | Senaryo puanlama ve toplu metrikler (görev başarısı, tool seçimi, onay uyumu, retrieval, atıf, maliyet, gecikme) |
| `ragas_eval.py` | RAGAS faithfulness + context precision (sabit yargıç model) |
| `analyze_traces.py` | Başarısız senaryoları hata sınıflarına ayırır, trace istatistiklerini çıkarır |

```bash
pip install -e ".[eval,llm]"
python eval/run_eval.py --providers azure_openai,gemini,claude --ragas --judge azure_openai
for p in azure_openai gemini claude; do python eval/analyze_traces.py --provider $p; done
```

Yargıç model tüm sağlayıcılar için aynıdır (varsayılan Azure OpenAI); aksi halde her model kendi cevabını
puanlamış olur. `--judge` ile değiştirilebilir.
