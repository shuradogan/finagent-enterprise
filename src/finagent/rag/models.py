from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from finagent.schemas import Citation


class Chunk(BaseModel):
    id: str                       # "<doc_id>#<ordinal>" - this is what answers cite
    doc_id: str
    title: str
    source: str
    doc_type: str                 # product_doc | policy | fee_tariff | complaint
    section: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        """Contextual header + body: improves dense recall on short chunks (fee rows)."""
        head = f"{self.title} > {self.section}" if self.section else self.title
        return f"{head}\n{self.content}"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)  # per-stage scores for debugging/eval

    def citation(self) -> Citation:
        return Citation(chunk_id=self.chunk.id, source=self.chunk.source, title=self.chunk.title,
                        snippet=self.chunk.content[:180])
