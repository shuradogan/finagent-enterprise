"""Provider comparison on the 80-scenario eval set.

    python eval/run_eval.py --providers mock                                  # offline baseline
    python eval/run_eval.py --providers azure_openai,gemini,claude --ragas --judge azure_openai

Per provider it writes eval/results/<provider>.json (scenario records + aggregate) and a
trace file traces/eval-<provider>-<ts>.jsonl; then regenerates eval/results/summary.md
from every results file present.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))

from metrics import aggregate, score  # noqa: E402

from finagent.config import get_settings  # noqa: E402
from finagent.graph import FinAgent  # noqa: E402
from finagent.mcp_servers.mock_data import SEED  # noqa: E402
from finagent.tracing import Tracer  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"

COLUMNS = [
    ("task_success", "Görev başarısı", "%"), ("intent_accuracy", "Router doğruluğu", "%"),
    ("tool_selection_accuracy", "Doğru tool seçimi", "%"), ("confirmation_compliance", "Onay uyumu", "%"),
    ("refusal_accuracy", "Kapsam dışı ret", "%"), ("retrieval_hit", "Retrieval hit@5", "%"),
    ("context_precision_id", "Context precision (ID)", "f"), ("citation_accuracy", "Doğru kaynak", "%"),
    ("ragas_faithfulness", "Faithfulness (RAGAS)", "f"), ("ragas_context_precision", "Context precision (RAGAS)", "f"),
    ("faithfulness_proxy", "Faithfulness (lexical proxy)", "f"),
    ("latency_p50_ms", "Gecikme p50 (ms/tur)", "n"), ("latency_p95_ms", "Gecikme p95 (ms/tur)", "n"),
    ("avg_input_tokens_per_turn", "Girdi token/tur", "n"), ("avg_output_tokens_per_turn", "Çıktı token/tur", "n"),
    ("cost_per_scenario_usd", "Maliyet/senaryo ($)", "c"), ("total_cost_usd", "Toplam maliyet ($)", "c"),
]


def run_provider(provider: str, scenarios: list[dict], trace_dir: str) -> tuple[list[dict], str]:
    run_id = f"eval-{provider}-{time.strftime('%Y%m%d-%H%M%S')}"
    tracer = Tracer(run_id=run_id, directory=trace_dir)
    settings = get_settings().model_copy(update={"llm_provider": provider})
    fa = FinAgent(settings, provider=provider, tracer=tracer)
    records = []
    try:
        for s in scenarios:
            fa.backend.data = copy.deepcopy(SEED)
            fa.backend.write_log.clear()
            sid = f"{s['id']}-{provider}"
            turns, error = [], None
            try:
                for t in s["turns"]:
                    turns.append(fa.run_turn(sid, s["customer_id"], t))
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            rec = score(s, turns, [w["tool"] for w in fa.backend.write_log], error)
            rec["provider"], rec["model"] = provider, fa.llm.model
            tracer.log("eval_scenario", sid, scenario=s["id"], success=rec["success"], intent=rec["intent"],
                       tools=rec["tools_called"], missing_terms=rec["missing_terms"], error=error)
            records.append(rec)
            mark = "✓" if rec["success"] else "✗"
            print(f"  {mark} {s['id']} {s['category']:<15} {rec['intent']!s:<15} {','.join(rec['tools_called'])[:60]}")
    finally:
        fa.close()
    return records, str(tracer.path)


def fmt(v, kind: str) -> str:
    if v is None:
        return "—"
    if kind == "%":
        return f"{v * 100:.1f}%"
    if kind == "f":
        return f"{v:.3f}"
    if kind == "c":
        return f"{v:.4f}"
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def write_summary() -> str:
    data = {}
    for p in sorted(RESULTS.glob("*.json")):
        if p.name.startswith(("error_taxonomy", "summary")):
            continue
        body = json.loads(p.read_text(encoding="utf-8"))
        data[body["provider"]] = body
    order = [p for p in ("azure_openai", "gemini", "claude", "mock") if p in data]
    head = "| Metrik | " + " | ".join(f"{p} (`{data[p]['model']}`)" for p in order) + " |"
    lines = ["# Eval özeti", "", f"80 senaryo · {', '.join(order)}", "", head, "|---|" + "---|" * len(order)]
    for key, label, kind in COLUMNS:
        vals = [data[p]["aggregate"].get(key) for p in order]
        if all(v is None for v in vals):
            continue
        lines.append(f"| {label} | " + " | ".join(fmt(v, kind) for v in vals) + " |")
    lines += ["", "Kategori bazında görev başarısı:", "", "| Kategori | " + " | ".join(order) + " |",
              "|---|" + "---|" * len(order)]
    cats = list(dict.fromkeys(c for p in order for c in data[p]["aggregate"]["by_category"]))
    for c in cats:
        lines.append(f"| {c} | " + " | ".join(fmt(data[p]["aggregate"]["by_category"].get(c), "%") for p in order) + " |")
    md = "\n".join(lines) + "\n"
    (RESULTS / "summary.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", default="mock")
    ap.add_argument("--scenarios", default=str(HERE / "scenarios.yaml"))
    ap.add_argument("--only", default=None, help="comma-separated scenario ids")
    ap.add_argument("--ragas", action="store_true")
    ap.add_argument("--judge", default="azure_openai")
    ap.add_argument("--trace-dir", default=get_settings().trace_dir)
    args = ap.parse_args()

    logging.getLogger("mcp").setLevel(logging.ERROR)
    scenarios = yaml.safe_load(Path(args.scenarios).read_text(encoding="utf-8"))
    if args.only:
        wanted = set(args.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in wanted]
    RESULTS.mkdir(parents=True, exist_ok=True)
    for provider in args.providers.split(","):
        provider = provider.strip()
        print(f"\n== {provider} ({len(scenarios)} senaryo)")
        t0 = time.time()
        records, trace_path = run_provider(provider, scenarios, args.trace_dir)
        ragas = None
        if args.ragas and provider != "mock":
            from ragas_eval import run_ragas

            ragas = run_ragas(records, args.judge)
            for r in records:
                r["ragas"] = ragas.get(r["id"])
        agg = aggregate(records, ragas)
        body = {"provider": provider, "model": records[0]["model"] if records else "", "judge": args.judge if ragas else None,
                "trace_file": trace_path, "wall_time_s": round(time.time() - t0, 1), "aggregate": agg,
                "records": records}
        (RESULTS / f"{provider}.json").write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"   task success {agg['task_success']}, tool selection {agg['tool_selection_accuracy']}, "
              f"intent {agg['intent_accuracy']}, ${agg['total_cost_usd']}")
    print("\n" + write_summary())


if __name__ == "__main__":
    main()
