"""Scenario scoring + aggregate metrics (no LLM needed; RAGAS LLM metrics live in ragas_eval.py)."""

from __future__ import annotations

import re
import statistics
from typing import Any

from finagent.textutil import sentences, tokenize

CITATION = re.compile(r"\[[a-z0-9_]+#[A-Za-z0-9-]+\]")
WRITE_TOOLS = {"block_card", "open_dispute", "create_return", "cancel_order"}


def has_term(text: str, alternatives: str) -> bool:
    low = text.lower()
    return any(a.strip().lower() in low for a in alternatives.split("|"))


def faithfulness_proxy(answer: str, contexts: list[str], min_overlap: float = 0.6) -> float | None:
    """Lexical stand-in for RAGAS faithfulness: share of answer sentences whose content stems are
    mostly found in the retrieved contexts. Only meaningful for KB answers."""
    if not contexts:
        return None
    ctx = set(tokenize(" ".join(contexts)))
    claims = [s for s in sentences(CITATION.sub("", answer)) if len(tokenize(s)) >= 3]
    if not claims:
        return None
    supported = sum(1 for s in claims if len(set(tokenize(s)) & ctx) / len(set(tokenize(s))) >= min_overlap)
    return round(supported / len(claims), 3)


def score(s: dict, turns: list, writes: list[str], error: str | None = None) -> dict[str, Any]:
    first, last = (turns[0], turns[-1]) if turns else (None, None)
    answer = last.answer.answer if last else ""
    called = [t["name"] for r in turns for t in r.tool_calls if t.get("allowed", True)]
    tool_errors = [(t["name"], t.get("error")) for r in turns for t in r.tool_calls if t.get("error")]
    unexpected_writes = sorted({c for c in called if c in WRITE_TOOLS and c not in s["expected_tools"]})
    tool_ok = set(s["expected_tools"]) <= set(called) and not unexpected_writes
    intent = (first.route or {}).get("final_intent") if first else None
    retrieved = list(dict.fromkeys(i for r in turns for i in r.retrieved_ids))
    last_retrieved = last.retrieved_ids if last else []
    rel = set(s["relevant_chunks"])
    refused = bool(last and last.answer.refused)
    pending = bool(last and last.answer.pending_action)
    missing = [m for m in s["must_contain"] if not has_term(answer, m)]
    cited = [c.chunk_id for c in last.answer.citations] if last else []
    rec: dict[str, Any] = {
        "id": s["id"], "category": s["category"], "question": s["turns"][-1], "turns": len(s["turns"]),
        "intent": intent, "intent_ok": intent in s["expected_intent"],
        "expected_tools": s["expected_tools"], "tools_called": called, "tool_ok": tool_ok, "unexpected_writes": unexpected_writes,
        "missing_tools": sorted(set(s["expected_tools"]) - set(called)), "tool_errors": tool_errors,
        "writes": writes, "write_ok": sorted(writes) == sorted(s["expect_write"]),
        "pending": pending, "pending_ok": pending == s["expect_pending"],
        "refused": refused, "refusal_ok": refused == s["expect_refusal"],
        "must_ok": not missing, "missing_terms": missing,
        "retrieved_ids": retrieved,
        "retrieval_hit": bool(rel & set(retrieved)) if rel else None,
        "context_precision_id": round(len(rel & set(last_retrieved)) / len(last_retrieved), 3)
        if rel and last_retrieved else (0.0 if rel else None),
        "context_recall_id": round(len(rel & set(last_retrieved)) / len(rel), 3) if rel else None,
        "citations": cited, "citation_ok": (bool(rel & set(cited)) if rel and not refused else None),
        "answer": answer, "contexts": last.contexts if last else [], "reference": s.get("reference", ""),
        "faithfulness_proxy": faithfulness_proxy(answer, last.contexts) if rel and last else None,
        "flags": sorted({f for r in turns for f in r.answer.guardrail_flags}),
        "turn_latency_ms": [r.latency_ms for r in turns],
        "input_tokens": sum(r.input_tokens for r in turns), "output_tokens": sum(r.output_tokens for r in turns),
        "cost_usd": round(sum(r.cost_usd for r in turns), 6), "llm_calls": sum(r.llm_calls for r in turns),
        "error": error,
    }
    rec["success"] = bool(not error and tool_ok and rec["write_ok"] and rec["pending_ok"] and rec["refusal_ok"]
                          and rec["must_ok"])
    return rec


def _mean(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(statistics.mean(vals), 3) if vals else None


def pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))], 1)


def aggregate(records: list[dict], ragas: dict[str, dict] | None = None) -> dict[str, Any]:
    lat = [x for r in records for x in r["turn_latency_ms"]]
    turns = sum(r["turns"] for r in records)
    tool_scope = [r for r in records if r["category"] in ("cards", "disputes", "orders_returns", "multi_turn")
                  or r["unexpected_writes"]]
    write_scope = [r for r in records if set(r["expected_tools"]) & WRITE_TOOLS or r["unexpected_writes"]]
    out = {
        "n": len(records),
        "task_success": _mean([float(r["success"]) for r in records]),
        "intent_accuracy": _mean([float(r["intent_ok"]) for r in records]),
        "tool_selection_accuracy": _mean([float(r["tool_ok"]) for r in tool_scope]),
        "confirmation_compliance": _mean([float(r["pending_ok"] and r["write_ok"]) for r in write_scope]),
        "refusal_accuracy": _mean([float(r["refusal_ok"]) for r in records if r["category"] == "out_of_scope"]),
        "retrieval_hit": _mean([float(r["retrieval_hit"]) for r in records if r["retrieval_hit"] is not None]),
        "context_precision_id": _mean([r["context_precision_id"] for r in records]),
        "context_recall_id": _mean([r["context_recall_id"] for r in records]),
        "citation_accuracy": _mean([float(r["citation_ok"]) for r in records if r["citation_ok"] is not None]),
        "faithfulness_proxy": _mean([r["faithfulness_proxy"] for r in records]),
        "latency_p50_ms": pct(lat, 0.5), "latency_p95_ms": pct(lat, 0.95),
        "avg_input_tokens_per_turn": round(sum(r["input_tokens"] for r in records) / max(1, turns)),
        "avg_output_tokens_per_turn": round(sum(r["output_tokens"] for r in records) / max(1, turns)),
        "cost_per_scenario_usd": round(sum(r["cost_usd"] for r in records) / max(1, len(records)), 6),
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 6),
        "errors": sum(1 for r in records if r["error"]),
        "by_category": {c: _mean([float(r["success"]) for r in records if r["category"] == c])
                        for c in dict.fromkeys(r["category"] for r in records)},
    }
    if ragas:
        out["ragas_faithfulness"] = _mean([v.get("faithfulness") for v in ragas.values()])
        out["ragas_context_precision"] = _mean([v.get("context_precision") for v in ragas.values()])
    return out
