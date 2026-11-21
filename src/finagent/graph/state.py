"""Graph state. Keys without reducers are overwritten; per-turn keys are reset by the turn input."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # --- persisted across turns (checkpointer) ---
    session_id: str
    customer_id: str
    history: list[dict[str, str]]       # [{role, content}] - PII-masked
    summary: str                        # rolling summary of older turns
    records: list[dict[str, Any]]       # earlier tool results (masked) for selective recall
    pending_action: dict[str, Any] | None
    agent: str | None                   # last specialist - used for sticky routing
    turn: int
    writes: int

    # --- per turn ---
    user_input: str                     # already PII-masked by the orchestrator
    confirm_request: dict[str, Any] | None   # {"action_id", "approve"} from the /confirm channel
    route: dict[str, Any] | None
    retrieved: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    draft: str
    flags: list[str]
    answer: dict[str, Any] | None
    next: str
