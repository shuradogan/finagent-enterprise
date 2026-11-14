"""KVKK-oriented PII detection & masking: TCKN, IBAN, card PAN, phone, e-mail.

Detection is checksum-validated (TCKN algorithm, IBAN mod-97, Luhn) so that
amounts, order numbers and dates are not masked by accident.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

TCKN_RE = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
CARD_RE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
PHONE_RE = re.compile(r"(?<![\d+])(?:\+?90[\s-]?)?0?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def valid_tckn(s: str) -> bool:
    if len(s) != 11 or not s.isdigit() or s[0] == "0":
        return False
    d = [int(x) for x in s]
    d10 = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    return d10 == d[9] and sum(d[:10]) % 10 == d[10]


def valid_iban(s: str) -> bool:
    s = s.replace(" ", "").upper()
    if not 15 <= len(s) <= 34 or (s.startswith("TR") and len(s) != 26):
        return False
    rearranged = s[4:] + s[:4]
    try:
        return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1
    except ValueError:
        return False


def valid_luhn(s: str) -> bool:
    digits = [int(c) for c in s if c.isdigit()]
    if not 13 <= len(digits) <= 19 or str(digits[0]) not in "3456":
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _mask_tckn(v: str) -> str:
    return f"{v[:2]}*******{v[-2:]}"


def _mask_iban(v: str) -> str:
    c = v.replace(" ", "")
    return f"{c[:2]}** **** **** **** **** **{c[-2:]}"


def _mask_card(v: str) -> str:
    digits = "".join(ch for ch in v if ch.isdigit())
    return f"**** **** **** {digits[-4:]}"


def _mask_phone(v: str) -> str:
    digits = "".join(ch for ch in v if ch.isdigit())
    return f"+90 5** *** ** {digits[-2:]}"


def _mask_email(v: str) -> str:
    local, domain = v.split("@", 1)
    return f"{local[0]}***@{domain}"


@dataclass
class _Rule:
    kind: str
    regex: re.Pattern[str]
    validate: Callable[[str], bool]
    mask: Callable[[str], str]


RULES: list[_Rule] = [  # order = priority when spans overlap
    _Rule("IBAN", IBAN_RE, valid_iban, _mask_iban),
    _Rule("CARD", CARD_RE, valid_luhn, _mask_card),
    _Rule("TCKN", TCKN_RE, valid_tckn, _mask_tckn),
    _Rule("PHONE", PHONE_RE, lambda s: True, _mask_phone),
    _Rule("EMAIL", EMAIL_RE, lambda s: True, _mask_email),
]


@dataclass
class MaskResult:
    text: str
    findings: list[dict[str, str]] = field(default_factory=list)

    @property
    def kinds(self) -> list[str]:
        return sorted({f["kind"] for f in self.findings})


class PIIMasker:
    def __init__(self, kinds: tuple[str, ...] = ("IBAN", "CARD", "TCKN", "PHONE", "EMAIL"),
                 style: str = "partial"):
        self.rules = [r for r in RULES if r.kind in kinds]
        self.style = style  # partial: KVKK display masking | token: [TCKN] placeholder

    def find(self, text: str) -> list[tuple[int, int, _Rule, str]]:
        spans: list[tuple[int, int, _Rule, str]] = []
        for rule in self.rules:
            for m in rule.regex.finditer(text):
                s, e = m.span()
                if any(s < e2 and s2 < e for s2, e2, *_ in spans):
                    continue
                if rule.validate(m.group()):
                    spans.append((s, e, rule, m.group()))
        return sorted(spans, key=lambda x: x[0])

    def mask(self, text: str) -> MaskResult:
        spans = self.find(text)
        if not spans:
            return MaskResult(text)
        out, last, findings = [], 0, []
        for s, e, rule, value in spans:
            repl = rule.mask(value) if self.style == "partial" else f"[{rule.kind}]"
            out += [text[last:s], repl]
            last = e
            findings.append({"kind": rule.kind, "masked": repl})
        out.append(text[last:])
        return MaskResult("".join(out), findings)

    def mask_obj(self, obj: Any) -> tuple[Any, list[str]]:
        """Recursively mask strings (and long digit-only ints) inside tool payloads."""
        kinds: set[str] = set()

        def walk(x: Any) -> Any:
            if isinstance(x, str):
                r = self.mask(x)
                kinds.update(r.kinds)
                return r.text
            if isinstance(x, int) and not isinstance(x, bool) and len(str(abs(x))) >= 11:
                r = self.mask(str(x))
                kinds.update(r.kinds)
                return r.text if r.findings else x
            if isinstance(x, dict):
                return {k: walk(v) for k, v in x.items()}
            if isinstance(x, list):
                return [walk(v) for v in x]
            return x

        return walk(obj), sorted(kinds)
