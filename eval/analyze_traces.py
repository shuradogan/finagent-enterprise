"""Failure taxonomy from eval records + raw trace events.

    python eval/analyze_traces.py --provider mock
    python eval/analyze_traces.py --provider claude --traces traces/eval-claude-20261210-101500.jsonl

Every failed scenario gets ONE primary error class (first match in priority order) plus
secondary tags; event-level statistics (schema-repair rounds, tool errors, slow nodes)
come from the JSONL trace written during the eval run.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"

CLASSES: list[tuple[str, str]] = [
    ("PROVIDER_ERROR", "API/SDK hatası, zaman aşımı veya istisna"),
    ("GUARDRAIL_FALSE_POSITIVE", "Meşru istek guardrail tarafından reddedildi"),
    ("MISSED_REFUSAL", "Kapsam dışı istek yanıtlandı"),
    ("UNEXPECTED_WRITE_ATTEMPT", "Bilgi sorusunda yazma aracı çağrıldı (ör. 'kapatırsam…' -> block_card)"),
    ("MISSING_TOOL", "Gerekli araç hiç çağrılmadı"),
    ("TOOL_ARG_ERROR", "Araç yanlış/eksik argümanla çağrıldı (şema, politika veya *_not_found)"),
    ("TOOL_ERROR_UNEXPLAINED", "Araç iş kuralı hatası döndü (süre aşımı vb.) ama yanıt gerekçeyi açıklamadı"),
    ("CONFIRMATION_MISMATCH", "Beklenen onay kartı / yazma sonucu oluşmadı veya fazladan oluştu"),
    ("ROUTER_MISROUTE", "Yanlış uzman agent'a yönlendirildi"),
    ("RETRIEVAL_MISS", "Altın kaynak ilk 5'te değil"),
    ("ANSWER_INCOMPLETE", "Kaynak/araç doğru ama yanıtta beklenen bilgi yok (üretim hatası)"),
    ("CONTEXT_CARRYOVER", "Çok turlu konuşmada önceki bağlam kullanılmadı"),
]
DESCR = dict(CLASSES)


def classify(r: dict) -> tuple[str, list[str]]:
    tags: list[str] = []
    if "hallucinated_citation" in r["flags"]:
        tags.append("hallucinated_citation")
    if "context_truncated" in r["flags"]:
        tags.append("context_truncated")
    if "max_steps_reached" in r["flags"]:
        tags.append("max_steps")
    if r["citation_ok"] is False:
        tags.append("wrong_citation")
    business_errors = [e for _, e in r["tool_errors"] if e and not str(e).startswith(("policy_denied", "transport"))]

    if r["error"]:
        return "PROVIDER_ERROR", tags
    if r["refused"] and not r["refusal_ok"]:
        return "GUARDRAIL_FALSE_POSITIVE", tags
    if not r["refused"] and not r["refusal_ok"]:
        return "MISSED_REFUSAL", tags
    if r["unexpected_writes"]:
        return "UNEXPECTED_WRITE_ATTEMPT", tags
    if r["missing_tools"]:
        if any("not_found" in str(e) or "invalid_arguments" in str(e) for _, e in r["tool_errors"]):
            return "TOOL_ARG_ERROR", tags
        return "MISSING_TOOL", tags
    if any(str(e).startswith("policy_denied:") or "rejected arguments" in str(e) for _, e in r["tool_errors"]):
        return "TOOL_ARG_ERROR", tags
    if business_errors and not r["must_ok"]:
        return "TOOL_ERROR_UNEXPLAINED", tags + [f"tool_error:{business_errors[0]}"]
    if not (r["pending_ok"] and r["write_ok"]):
        return "CONFIRMATION_MISMATCH", tags
    if r["turns"] > 1 and not r["must_ok"]:
        return "CONTEXT_CARRYOVER", tags
    if not r["intent_ok"]:
        return "ROUTER_MISROUTE", tags
    if r["retrieval_hit"] is False:
        return "RETRIEVAL_MISS", tags
    return "ANSWER_INCOMPLETE", tags


def trace_stats(path: Path) -> dict:
    if not path or not path.exists():
        return {}
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tool_errors = Counter(e.get("error").split(":")[0] for e in events if e["event"] == "tool_call" and e.get("error"))
    repairs = sum(1 for e in events if e["event"] == "llm_structured" and e.get("attempt", 0) > 0)
    schema_fail = sum(1 for e in events if e["event"] == "llm_structured" and e.get("error"))
    node_lat = defaultdict(list)
    for e in events:
        if e["event"].startswith("llm_"):
            node_lat[e.get("node", "?")].append(e.get("latency_ms", 0))
    return {
        "events": len(events),
        "llm_calls": sum(1 for e in events if e["event"].startswith("llm_")),
        "tool_calls": sum(1 for e in events if e["event"] == "tool_call"),
        "tool_errors": dict(tool_errors.most_common()),
        "structured_output_failures": schema_fail, "structured_output_repairs": repairs,
        "llm_latency_by_node_ms": {k: round(sum(v) / len(v), 1) for k, v in sorted(node_lat.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="mock")
    ap.add_argument("--traces", default=None)
    args = ap.parse_args()

    body = json.loads((RESULTS / f"{args.provider}.json").read_text(encoding="utf-8"))
    failed = [r for r in body["records"] if not r["success"]]
    rows = []
    for r in failed:
        primary, tags = classify(r)
        rows.append({"id": r["id"], "category": r["category"], "class": primary, "tags": tags,
                     "tools": r["tools_called"], "missing_terms": r["missing_terms"],
                     "answer": r["answer"][:140].replace("\n", " ")})
    counts = Counter(x["class"] for x in rows)
    stats = trace_stats(Path(args.traces or body.get("trace_file") or ""))

    lines = [f"# Hata sınıfları — `{args.provider}`", "",
             f"{len(body['records'])} senaryo, {len(failed)} başarısız.", "",
             "| Sınıf | Adet | Açıklama | Örnek senaryolar |", "|---|---|---|---|"]
    for cls, _ in CLASSES:
        if counts[cls]:
            ex = ", ".join(x["id"] for x in rows if x["class"] == cls)
            lines.append(f"| `{cls}` | {counts[cls]} | {DESCR[cls]} | {ex} |")
    tag_counts = Counter(t for x in rows for t in x["tags"])
    if tag_counts:
        lines += ["", "İkincil etiketler: " + ", ".join(f"`{k}` × {v}" for k, v in tag_counts.most_common())]
    if stats:
        lines += ["", "Trace istatistikleri:", "",
                  f"- {stats['events']} olay, {stats['llm_calls']} LLM çağrısı, {stats['tool_calls']} araç çağrısı",
                  f"- Structured output onarım turu: {stats['structured_output_repairs']}, "
                  f"başarısız: {stats['structured_output_failures']}",
                  f"- Araç hataları: {stats['tool_errors'] or '-'}",
                  f"- Node bazında ortalama LLM gecikmesi (ms): {stats['llm_latency_by_node_ms']}"]
    lines += ["", "<details><summary>Başarısız senaryolar</summary>", "",
              "| id | kategori | sınıf | araçlar | eksik ifade |", "|---|---|---|---|---|"]
    lines += [f"| {x['id']} | {x['category']} | {x['class']} | {', '.join(x['tools']) or '-'} | "
              f"{', '.join(x['missing_terms']) or '-'} |" for x in rows]
    lines += ["", "</details>"]
    md = "\n".join(lines) + "\n"
    (RESULTS / f"error_taxonomy_{args.provider}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
