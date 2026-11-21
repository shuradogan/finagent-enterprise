from finagent.context import ConversationMemory, TokenBudget
from finagent.llm.mock import MockLLM
from finagent.rag.models import Chunk, RetrievedChunk
from finagent.tracing import Tracer


def _rc(i, words=200):
    return RetrievedChunk(chunk=Chunk(id=f"d#{i}", doc_id="d", title="t", source="s", doc_type="x",
                                      content=" ".join(["kelime"] * words)), score=1.0)


def test_budget_plan_respects_total():
    plan = TokenBudget(total=2000, output_reserve=500).plan("sistem " * 100)
    assert plan.used + plan.output_reserve <= 2000


def test_fit_chunks_truncates_last():
    out = TokenBudget.fit_chunks([_rc(1), _rc(2), _rc(3)], budget=500)
    assert 1 < len(out) <= 3
    assert out[-1].chunk.content.endswith("…") or len(out) == 3


def test_fit_history_keeps_newest():
    hist = [{"role": "user", "content": f"mesaj {i} " + "x " * 50} for i in range(20)]
    kept = TokenBudget.fit_history(hist, budget=200)
    assert kept and kept[-1] == hist[-1] and len(kept) < 20


def test_select_records_prefers_relevant():
    mem = ConversationMemory(MockLLM(tracer=Tracer(enabled=False)))
    records = [
        {"tool": "list_orders", "result": {"orders": [{"order_id": "ORD-70001"}]}, "turn": 1},
        {"tool": "list_cards", "result": {"cards": [{"card_id": "CRD-1001", "product": "Gold Kredi Kartı"}]}, "turn": 2},
        {"tool": "get_dispute_status", "result": {"dispute_id": "DSP-5001"}, "turn": 3},
    ]
    picked = mem.select_records(records, "Gold kredi kartım", k=1)
    assert picked[0]["tool"] == "list_cards"


def test_summarize_only_after_threshold():
    mem = ConversationMemory(MockLLM(tracer=Tracer(enabled=False)), keep_turns=1, summarize_after=2)
    hist = [{"role": r, "content": f"{r} {i}"} for i in range(3) for r in ("user", "assistant")]
    summary, rest, did = mem.maybe_summarize(hist, "")
    assert did and summary and sum(m["role"] == "user" for m in rest) == 1
    _, rest2, did2 = mem.maybe_summarize(hist[:2], "")
    assert not did2 and rest2 == hist[:2]
