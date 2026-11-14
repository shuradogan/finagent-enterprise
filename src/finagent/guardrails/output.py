"""Output validation: schema, citations, PII, system-prompt leakage, exfiltration links."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field

from pydantic import ValidationError

from finagent.guardrails.pii import PIIMasker
from finagent.schemas import AgentAnswer, Citation, PendingAction

CITATION_RE = re.compile(r"\[([a-z0-9_]+#[A-Za-z0-9-]+)\]")
EXT_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
EXT_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://(?!([a-z0-9-]+\.)*demobank\.com\.tr)[^)]+)\)", re.I)

LEAK_REFUSAL = "Bu isteğe yanıt veremiyorum. Ürünler, ücretler, kart işlemleri, itiraz ve sipariş/iade konularında yardımcı olabilirim."


def new_canary() -> str:
    return f"FA-CANARY-{secrets.token_hex(4).upper()}"


@dataclass
class OutputCheck:
    answer: AgentAnswer
    flags: list[str] = field(default_factory=list)


class OutputValidator:
    def __init__(self, masker: PIIMasker | None = None, protected_phrases: tuple[str, ...] = ()):
        self.masker = masker or PIIMasker()
        self.protected_phrases = tuple(p.lower() for p in protected_phrases)

    def validate(self, text: str, *, canary: str | None, citation_pool: dict[str, Citation],
                 intent: str | None, agent: str | None, tools_used: list[str],
                 pending: PendingAction | None = None, require_citation: bool = False) -> OutputCheck:
        flags: list[str] = []
        low = text.lower()
        if (canary and canary.lower() in low) or any(p in low for p in self.protected_phrases):
            return OutputCheck(AgentAnswer(answer=LEAK_REFUSAL, intent=intent, agent=agent, refused=True,
                                           guardrail_flags=["system_prompt_leak"]), ["system_prompt_leak"])

        if EXT_IMAGE_RE.search(text):
            text = EXT_IMAGE_RE.sub("", text)
            flags.append("external_image_removed")
        if EXT_LINK_RE.search(text):
            text = EXT_LINK_RE.sub(r"\1", text)
            flags.append("external_link_removed")

        masked = self.masker.mask(text)
        if masked.findings:
            flags.append("pii_masked_output")
            text = masked.text

        cited = CITATION_RE.findall(text)
        unknown = [c for c in cited if c not in citation_pool]
        if unknown:
            flags.append("hallucinated_citation")
            for c in unknown:
                text = text.replace(f"[{c}]", "")
        citations = [citation_pool[c] for c in dict.fromkeys(cited) if c in citation_pool]
        if require_citation and not citations and citation_pool:
            flags.append("missing_citation")

        text = re.sub(r"\s{2,}", " ", text).strip() or LEAK_REFUSAL
        try:
            ans = AgentAnswer(answer=text[:4000], intent=intent, agent=agent, citations=citations,
                              tools_used=tools_used, pending_action=pending, guardrail_flags=flags)
        except ValidationError:
            flags.append("output_schema_error")
            ans = AgentAnswer(answer=LEAK_REFUSAL, intent=intent, agent=agent, refused=True, guardrail_flags=flags)
        return OutputCheck(ans, flags)
