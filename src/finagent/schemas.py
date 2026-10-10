"""Shared Pydantic models. Every LLM-facing structure is validated through these."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

Intent = Literal["product_fees", "cards", "disputes", "orders_returns", "out_of_scope", "smalltalk"]
SPECIALIST_INTENTS: tuple[str, ...] = ("product_fees", "cards", "disputes", "orders_returns")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Citation(BaseModel):
    chunk_id: str
    source: str
    title: str = ""
    snippet: str = ""


class RouteDecision(BaseModel):
    """Structured output of the router agent."""

    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=300)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    call_id: str
    name: str
    ok: bool
    content: dict[str, Any] | list[Any] | str
    error: str | None = None


class PendingAction(BaseModel):
    """A write operation waiting for explicit user confirmation."""

    id: str
    tool: str
    server: str = ""
    arguments: dict[str, Any]
    summary: str
    customer_id: str
    created_at: datetime = Field(default_factory=utcnow)
    expires_at: datetime


class AgentAnswer(BaseModel):
    """Final answer contract returned to channels (API / UI / voice)."""

    answer: str = Field(min_length=1, max_length=4000)
    intent: Intent | None = None
    agent: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    pending_action: PendingAction | None = None
    refused: bool = False
    guardrail_flags: list[str] = Field(default_factory=list)
