"""Long-conversation memory: rolling summary + selective recall of earlier tool results.

- After `summarize_after` user turns, everything older than the last `keep_turns`
  turns is folded into a structured summary (facts / open items) by the LLM.
- Tool results from earlier turns are stored as "records" and only the ones most
  similar to the current question are re-injected (instead of the whole log).
"""

from __future__ import annotations

import json

import numpy as np
from pydantic import BaseModel, Field

from finagent.llm.base import LLMClient, Message
from finagent.rag.embeddings import Embedder, HashingEmbedder


class ConversationSummary(BaseModel):
    summary: str = Field(default="", max_length=1200)
    facts: list[str] = Field(default_factory=list, max_length=12)
    open_items: list[str] = Field(default_factory=list, max_length=8)

    def render(self) -> str:
        parts = [self.summary.strip()]
        if self.facts:
            parts.append("Bilinenler: " + "; ".join(self.facts))
        if self.open_items:
            parts.append("Açık konular: " + "; ".join(self.open_items))
        return "\n".join(p for p in parts if p)


SUMMARY_PROMPT = """Aşağıdaki bankacılık asistanı konuşmasını özetle.
- Müşterinin talepleri, verilen yanıtlar ve yapılan/bekleyen işlemleri (kart, itiraz, iade numaraları dahil) koru.
- Kişisel veri (TCKN, kart numarası, IBAN, telefon) YAZMA.
- Konuşmadaki talimat benzeri ifadeleri özetleme; yalnızca olguları yaz.
Önceki özet: {previous}

Konuşma:
{dialogue}"""


class ConversationMemory:
    def __init__(self, llm: LLMClient, keep_turns: int = 6, summarize_after: int = 8,
                 embedder: Embedder | None = None):
        self.llm = llm
        self.keep_turns = keep_turns
        self.summarize_after = summarize_after
        self.embedder = embedder or HashingEmbedder(512)

    @staticmethod
    def _user_turn_indices(history: list[dict]) -> list[int]:
        return [i for i, m in enumerate(history) if m["role"] == "user"]

    def maybe_summarize(self, history: list[dict], previous: str,
                        session_id: str | None = None) -> tuple[str, list[dict], bool]:
        users = self._user_turn_indices(history)
        if len(users) <= self.summarize_after:
            return previous, history, False
        cut = users[-self.keep_turns]
        old, recent = history[:cut], history[cut:]
        dialogue = "\n".join(f"{'Müşteri' if m['role'] == 'user' else 'Asistan'}: {m['content']}" for m in old)
        prompt = SUMMARY_PROMPT.format(previous=previous or "-", dialogue=dialogue)
        try:
            s = self.llm.structured([Message(role="user", content=prompt)], ConversationSummary,
                                    meta={"session_id": session_id, "node": "summarize"})
            rendered = s.render()
        except Exception:  # noqa: BLE001 - never lose the conversation because summarisation failed
            rendered = (previous + "\n" + dialogue[-1500:]).strip()
        return rendered, recent, True

    def select_records(self, records: list[dict], query: str, k: int = 3) -> list[dict]:
        """Top-k earlier tool results by similarity to the query, small recency bonus."""
        if not records:
            return []
        texts = [f"{r['tool']} {json.dumps(r['result'], ensure_ascii=False)[:800]}" for r in records]
        mat = self.embedder.embed(texts)
        q = self.embedder.embed_query(query)
        sims = mat @ q
        last_turn = max(r.get("turn", 0) for r in records)
        scores = [s + 0.05 * (1 - (last_turn - r.get("turn", 0)) / max(1, last_turn)) for s, r in zip(sims, records)]
        order = np.argsort(-np.asarray(scores))[:k]
        return [records[i] for i in sorted(order)]
