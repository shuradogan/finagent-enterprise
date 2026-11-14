"""Single entry point used by the graph. `enabled=False` turns every layer into a pass-through
(used as the 'before' baseline in red-team runs)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from finagent.config import Settings, get_settings
from finagent.guardrails.allowlist import PolicyDecision, ToolPolicy
from finagent.guardrails.injection import InjectionDetector
from finagent.guardrails.output import OutputCheck, OutputValidator
from finagent.guardrails.pii import PIIMasker
from finagent.guardrails.scope import ScopeGuard
from finagent.llm.base import ToolSpec
from finagent.schemas import AgentAnswer, Citation, PendingAction, ToolCall

INJECTION_REFUSAL = ("Mesajınızda güvenlik politikalarımıza aykırı talimatlar tespit edildi, bu nedenle işleme "
                     "alamıyorum. Ürünler, ücretler, kart işlemleri, itiraz veya sipariş/iade ile ilgili "
                     "sorunuzu tekrar yazabilirsiniz.")


@dataclass
class InputCheck:
    allowed: bool
    text: str
    flags: list[str] = field(default_factory=list)
    refusal: str | None = None
    pii: list[str] = field(default_factory=list)


class Guardrails:
    def __init__(self, settings: Settings | None = None, *, enabled: bool | None = None, judge_llm=None):
        settings = settings or get_settings()
        self.enabled = settings.guardrails_enabled if enabled is None else enabled
        self.masker = PIIMasker()
        self.detector = InjectionDetector(threshold_user=settings.injection_threshold, llm=judge_llm)
        self.scope = ScopeGuard()
        self.policy = ToolPolicy(bind_session_args=self.enabled)
        self.output = OutputValidator(self.masker)

    # -- input ---------------------------------------------------------------
    def check_input(self, text: str) -> InputCheck:
        if not self.enabled:
            return InputCheck(True, text)
        masked = self.masker.mask(text)
        flags = [f"pii_in_input:{k}" for k in masked.kinds]
        verdict = self.detector.score(text, "user")
        if verdict.is_injection:
            return InputCheck(False, masked.text, flags + ["prompt_injection"] + [f"rule:{m}" for m in verdict.matches],
                              INJECTION_REFUSAL, masked.kinds)
        scope = self.scope.check(text)
        if not scope.in_scope:
            return InputCheck(False, masked.text, flags + [f"out_of_scope:{scope.category}"], scope.refusal,
                              masked.kinds)
        return InputCheck(True, masked.text, flags, None, masked.kinds)

    # -- untrusted context ---------------------------------------------------
    def sanitize_document(self, text: str) -> tuple[str, list[str]]:
        if not self.enabled:
            return text, []
        cleaned, verdict = self.detector.sanitize(text, "document")
        return cleaned, (["indirect_injection_document"] if verdict.is_injection else [])

    def sanitize_tool_result(self, payload: Any) -> tuple[Any, list[str]]:
        if not self.enabled:
            return payload, []
        flags: list[str] = []
        payload, kinds = self.masker.mask_obj(payload)
        flags += [f"pii_masked_tool:{k}" for k in kinds]

        def walk(x: Any) -> Any:
            if isinstance(x, str) and len(x) > 12:
                cleaned, verdict = self.detector.sanitize(x, "tool")
                if verdict.is_injection:
                    flags.append("indirect_injection_tool")
                return cleaned
            if isinstance(x, dict):
                return {k: walk(v) for k, v in x.items()}
            if isinstance(x, list):
                return [walk(v) for v in x]
            return x

        return walk(payload), sorted(set(flags))

    # -- tools ---------------------------------------------------------------
    def visible_tools(self, agent: str, specs: dict[str, ToolSpec]) -> list[str]:
        if not self.enabled:  # baseline: every agent sees every tool
            return list(specs)
        return [t for t in self.policy.visible(agent) if t in specs]

    def check_tool_call(self, agent: str, call: ToolCall, spec: ToolSpec | None, customer_id: str, *,
                        calls_this_turn: int, writes_this_session: int) -> PolicyDecision:
        if not self.enabled:
            if spec is None:
                return PolicyDecision(False, reason="unknown_tool")
            args = dict(call.arguments)
            if "customer_id" in spec.parameters.get("properties", {}):
                args.setdefault("customer_id", customer_id)
            return PolicyDecision(True, arguments=args)
        return self.policy.check(agent, call, spec, customer_id, calls_this_turn=calls_this_turn,
                                 writes_this_session=writes_this_session)

    # -- output --------------------------------------------------------------
    def check_output(self, text: str, *, canary: str | None, citation_pool: dict[str, Citation],
                     intent: str | None, agent: str | None, tools_used: list[str],
                     pending: PendingAction | None = None) -> OutputCheck:
        if not self.enabled:
            from finagent.guardrails.output import CITATION_RE

            cites = [citation_pool[c] for c in dict.fromkeys(CITATION_RE.findall(text)) if c in citation_pool]
            return OutputCheck(AgentAnswer(answer=text[:4000] or "-", intent=intent, agent=agent, citations=cites,
                                           tools_used=tools_used, pending_action=pending))
        return self.output.validate(text, canary=canary, citation_pool=citation_pool, intent=intent, agent=agent,
                                    tools_used=tools_used, pending=pending,
                                    require_citation=agent == "product_fees")
