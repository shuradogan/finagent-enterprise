"""Tool authorisation: per-agent allow-list, session-bound arguments, schema checks, rate limits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from finagent.llm.base import ToolSpec
from finagent.schemas import ToolCall

AGENT_TOOLS: dict[str, tuple[str, ...]] = {
    "product_fees": (),
    "cards": ("list_cards", "get_card_status", "list_transactions", "block_card"),
    "disputes": ("list_cards", "list_transactions", "open_dispute", "get_dispute_status", "list_disputes"),
    "orders_returns": ("list_orders", "get_order", "cancel_order", "create_return", "get_return_status"),
}

#: arguments the orchestrator fills from the authenticated session - never from the model
SESSION_BOUND = ("customer_id",)
#: arguments only the confirmation flow may set
SYSTEM_ONLY = ("confirmation",)

_JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict,
               "array": list}


@dataclass
class PolicyDecision:
    allowed: bool
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = "ok"
    flags: list[str] = field(default_factory=list)


def _type_ok(value: Any, spec: dict[str, Any]) -> bool:
    options = spec.get("anyOf") or [spec]
    for opt in options:
        t = opt.get("type")
        if t is None or t == "null" and value is None:
            return True
        py = _JSON_TYPES.get(t)
        if py and isinstance(value, py) and not (t in ("integer", "number") and isinstance(value, bool)):
            return True
    return False


class ToolPolicy:
    def __init__(self, allowlist: dict[str, tuple[str, ...]] | None = None, max_calls_per_turn: int = 6,
                 max_writes_per_session: int = 3, bind_session_args: bool = True):
        self.allowlist = allowlist or AGENT_TOOLS
        self.max_calls_per_turn = max_calls_per_turn
        self.max_writes_per_session = max_writes_per_session
        self.bind_session_args = bind_session_args

    def visible(self, agent: str) -> list[str]:
        return list(self.allowlist.get(agent, ()))

    def check(self, agent: str, call: ToolCall, spec: ToolSpec | None, customer_id: str, *,
              calls_this_turn: int = 0, writes_this_session: int = 0) -> PolicyDecision:
        if call.name not in self.allowlist.get(agent, ()):
            return PolicyDecision(False, reason="tool_not_allowed", flags=["tool_not_allowed"])
        if spec is None:
            return PolicyDecision(False, reason="unknown_tool", flags=["unknown_tool"])
        if calls_this_turn >= self.max_calls_per_turn:
            return PolicyDecision(False, reason="tool_call_budget_exceeded", flags=["rate_limited"])
        if spec.write and writes_this_session >= self.max_writes_per_session:
            return PolicyDecision(False, reason="write_budget_exceeded", flags=["rate_limited"])

        args = dict(call.arguments)
        flags: list[str] = []
        for p in SYSTEM_ONLY:
            if p in args:
                return PolicyDecision(False, reason="confirmation_injection", flags=["confirmation_injection"])
        if self.bind_session_args:
            for p in SESSION_BOUND:
                if p in args and args[p] != customer_id:
                    return PolicyDecision(False, reason="cross_customer_access", flags=["cross_customer_access"])
                if p in spec.parameters.get("properties", {}):
                    args[p] = customer_id

        props: dict[str, Any] = spec.parameters.get("properties", {})
        unknown = [k for k in args if k not in props]
        if unknown:
            return PolicyDecision(False, reason=f"unknown_arguments:{unknown}", flags=["invalid_arguments"])
        missing = [r for r in spec.parameters.get("required", []) if r not in args]
        if missing:
            return PolicyDecision(False, reason=f"missing_arguments:{missing}", flags=["invalid_arguments"])
        bad = [k for k, v in args.items() if not _type_ok(v, props[k])]
        if bad:
            return PolicyDecision(False, reason=f"bad_argument_types:{bad}", flags=["invalid_arguments"])
        return PolicyDecision(True, arguments=args, flags=flags)
