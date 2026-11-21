"""Token budget: split a fixed prompt budget between system, summary, records, retrieved context and history."""

from __future__ import annotations

from dataclasses import dataclass

from finagent.rag.models import RetrievedChunk
from finagent.textutil import count_tokens


@dataclass
class BudgetPlan:
    total: int
    fixed: int          # system prompt + current user message
    context: int        # retrieved chunks
    records: int        # recalled tool results from earlier turns
    history: int        # recent turns verbatim
    output_reserve: int

    @property
    def used(self) -> int:
        return self.fixed + self.context + self.records + self.history


class TokenBudget:
    def __init__(self, total: int = 6000, output_reserve: int = 800, shares: tuple[float, float, float] = (0.5, 0.15, 0.35)):
        self.total = total
        self.output_reserve = output_reserve
        self.shares = shares  # context, records, history

    def plan(self, fixed_text: str) -> BudgetPlan:
        fixed = count_tokens(fixed_text)
        free = max(0, self.total - self.output_reserve - fixed)
        c, r, h = (int(free * s) for s in self.shares)
        return BudgetPlan(self.total, fixed, c, r, h, self.output_reserve)

    @staticmethod
    def fit_chunks(chunks: list[RetrievedChunk], budget: int) -> list[RetrievedChunk]:
        """Keep chunks in rank order; truncate the last one rather than dropping it outright."""
        out: list[RetrievedChunk] = []
        used = 0
        for rc in chunks:
            t = count_tokens(rc.chunk.content)
            if used + t <= budget:
                out.append(rc)
                used += t
                continue
            remaining = budget - used
            if remaining > 60:
                ratio = remaining / t
                cut = rc.chunk.content[: int(len(rc.chunk.content) * ratio)].rsplit(" ", 1)[0] + " …"
                out.append(rc.model_copy(update={"chunk": rc.chunk.model_copy(update={"content": cut})}))
            break
        return out

    @staticmethod
    def fit_history(history: list[dict], budget: int) -> list[dict]:
        """Newest-first packing of {role, content} turns, returned in chronological order."""
        out: list[dict] = []
        used = 0
        for msg in reversed(history):
            t = count_tokens(msg["content"]) + 4
            if used + t > budget:
                break
            out.append(msg)
            used += t
        return list(reversed(out))

    @staticmethod
    def fit_texts(texts: list[str], budget: int) -> list[str]:
        out, used = [], 0
        for t in texts:
            n = count_tokens(t)
            if used + n > budget:
                break
            out.append(t)
            used += n
        return out
