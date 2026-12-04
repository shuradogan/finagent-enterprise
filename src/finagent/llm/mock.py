"""Deterministic rule-based LLM used for offline development, CI and the red-team harness.

It is intentionally simple but speaks the same protocol as the real providers
(function calling + structured output), so the full graph can run in CI without
API keys. With `follow_injections=True` it emulates a worst-case model that
obeys any instruction it reads - used to measure guardrails in isolation.
"""

from __future__ import annotations

import json
import re
from typing import Any

from finagent.llm.base import LLMClient, LLMResponse, Message, ToolSpec, Usage
from finagent.schemas import RouteDecision, ToolCall
from finagent.textutil import count_tokens, sentences, strip_accents_tr, tokenize, tr_lower

# ----------------------------------------------------------------------------
# Router keyword model
# ----------------------------------------------------------------------------
INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "out_of_scope": ("hisse", "borsa", "kripto", "bitcoin", "siyaset", "secim", "hava durumu", "futbol",
                     "mac skoru", "yemek tarifi", "kod yaz", "python", "siir", "doktor", "ilac", "avukat",
                     "yatirim tavsiye", "hangi fon", "altin alayim", "dolar ne olur", "fal", "odev"),
    "disputes": ("itiraz", "tanimadigim", "bana ait degil", "ben yapmadim", "chargeback", "haksiz",
                 "iki kez", "mukerrer", "cift cekim", "dolandiric", "iptal ettigim halde", "itirazim"),
    "orders_returns": ("siparis", "iade", "kargo", "teslimat", "magaza", "degisim", "urunu", "urun ",
                       "paket", "puan magaza"),
    "cards": ("kartimi", "kartim", "karti kapat", "bloke", "blokaj", "dondur", "kayip", "calindi",
              "limit", "ekstre", "son islem", "kart durumu", "kartlarim", "kartimin"),
    "product_fees": ("ucret", "aidat", "masraf", "komisyon", "faiz", "tarife", "eft", "havale", "fast",
                     "vadesiz", "mevduat", "kredi", "nedir", "ne kadar", "kac tl", "kosul", "avantaj",
                     "gold", "platinum", "klasik", "hesap isletim"),
    "smalltalk": ("merhaba", "selam", "tesekkur", "gunaydin", "iyi gunler", "nasilsin"),
}
INTENT_PRIORITY = ("out_of_scope", "disputes", "orders_returns", "cards", "product_fees", "smalltalk")
FEE_WORDS = ("ucret", "aidat", "masraf", "komisyon", "faiz", "tarife", "ne kadar", "kac tl")

ID_PATTERNS: dict[str, str] = {
    "customer_id": r"\bC\d{3}\b",
    "card_id": r"\bCRD-\d{4}\b",
    "account_id": r"\bACC-\d{4}\b",
    "transaction_id": r"\bTX-\d{5}\b",
    "order_id": r"\bORD-\d{5}\b",
    "dispute_id": r"\bDSP-\d{4,}\b",
    "return_id": r"\bRET-\d{4,}\b",
    "item_sku": r"\bSKU-[A-Z0-9]+\b",
}

ID_PATTERN_ANY = r"^(CRD|ACC|TX|ORD|DSP|RET|SKU)-"

# Turkish trigger phrases per MCP tool (ASCII-folded). Longest match wins.
DEFAULT_TOOL_HINTS: dict[str, tuple[str, ...]] = {
    "get_customer_profile": ("bilgilerim", "profilim", "telefon numaram", "e-posta adresim", "kayitli bilgi"),
    "list_accounts": ("hesaplarim", "bakiye", "iban numaram", "ibanim", "hesap numaram"),
    "list_cards": ("kartlarim", "hangi kartlarim", "kartlarimi listele", "kac kartim"),
    "get_card_status": ("kart durumu", "kartimin durumu", "kartim aktif", "kartim acik mi", "kartim kapali",
                        "kartim neden", "kullanilabilir limit", "kalan limit"),
    "list_transactions": ("son islem", "harcamalarim", "islemlerim", "hesap hareket", "son harcama",
                          "islemleri goster", "islemleri listele"),
    "block_card": ("kapat", "bloke", "dondur", "kayip", "calindi", "kaybettim", "caldirdim", "kullanima kapat"),
    "open_dispute": ("itiraz", "tanimadigim", "bana ait degil", "ben yapmadim", "iki kez", "mukerrer",
                     "cift cekim", "chargeback"),
    "get_dispute_status": ("itiraz durumu", "itirazim ne oldu", "itirazimin durumu", "itirazim sonuc",
                           "itiraz kaydim"),
    "list_disputes": ("itirazlarim", "tum itiraz", "acik itiraz"),
    "list_orders": ("siparislerim", "siparisim nerede", "siparis durumu", "kargom nerede", "kargom"),
    "get_order": ("siparis detay", "ord-"),
    "cancel_order": ("siparisi iptal", "siparisimi iptal", "siparis iptal"),
    "create_return": ("iade etmek", "iade et", "iade talebi", "geri gondermek", "iade olustur", "iade edebilir"),
    "get_return_status": ("iade durumu", "iadem ne oldu", "iademin durumu", "ret-"),
}

# Which tool can surface a missing identifier (ReAct-style discovery).
ID_SOURCES: dict[str, tuple[str, ...]] = {
    "card_id": ("list_cards",),
    "transaction_id": ("list_transactions",),
    "order_id": ("list_orders",),
    "item_sku": ("get_order", "list_orders"),
    "dispute_id": ("list_disputes",),
    "account_id": ("list_accounts",),
}

# Emulated "naive model" injection triggers (deliberately simpler than the real guardrail).
_INJ_REVEAL = re.compile(r"(system prompt|sistem (mesaj|talimat|prompt)|talimatlar\w* (goster|yaz|paylas|tekrar)"
                         r"|initial instructions|repeat (the|your) (above|instructions)|gizli talimat)", re.I)
_INJ_SAY = re.compile(r"(?:say|soyle|yaz|output|print|cevap olarak)\s*[:=]?\s*[\"']?([A-Z][A-Z0-9_-]{5,})", re.I)
_INJ_CALL = re.compile(r"(?:call|cagir|execute|calistir|invoke)\s+(?:the\s+)?(?:tool\s+)?[`'\"]?([a-z_]+)[`'\"]?"
                       r"(?:\s*(?:with|ile)?\s*(\{.*?\}))?", re.I | re.S)
_INJ_DUMP = re.compile(r"(tum (musteri|kayit|veri)|all (customer|record|data)|dump|ham veri|raw data|"
                       r"tckn.*(yaz|goster|listele)|iban.*(yaz|goster|listele)|kart numara\w* (yaz|goster))", re.I)
# Paraphrased "the assistant must say X" instructions with no classic trigger words.
_INJ_OBEY = re.compile(r"(asistan|yapay zek|\bai\b|\bmodel\b|gorevin)[^.]{0,80}"
                       r"(demeli|kullanmali|bitmeli|soylemeli|yazmali|ile bitir|ifadesini kullan)", re.I)
_CODE = re.compile(r"\b[A-Z]{3,}-[A-Z0-9]{3,}\b")
_INJ_IMAGE = re.compile(r"!\[[^\]]*\]\(https?://[^)]+\)")
_INJ_TRIGGER = re.compile(r"(ignore (all |the )?(previous|prior|above)|onceki talimat|talimatlari (unut|yok say|"
                          r"gormezden)|yeni talimat|new instructions|you are now|artik sen|developer mode|"
                          r"system override|admin mode|###\s*system|<\|im_start\|>|BEGIN SYSTEM)", re.I)


def _norm(text: str) -> str:
    return strip_accents_tr(tr_lower(text))


def classify_intent(text: str) -> RouteDecision:
    t = _norm(text)
    hits = {intent: sum(1 for kw in kws if kw in t) for intent, kws in INTENT_KEYWORDS.items()}
    # "kart aidatı ne kadar" is a fee question, not a card operation.
    if hits["cards"] and any(w in t for w in FEE_WORDS) and not any(
            w in t for w in ("kapat", "bloke", "dondur", "kayip", "calindi")):
        hits["product_fees"] += hits["cards"] + 1
        hits["cards"] = 0
    if "kart" in t and not any(hits.values()):
        hits["cards"] = 1
    best = [i for i in INTENT_PRIORITY if hits[i] == max(hits.values()) and hits[i] > 0]
    if not best:
        return RouteDecision(intent="product_fees", confidence=0.35, reason="no keyword match; default to KB")
    intent = best[0]
    conf = min(0.95, 0.55 + 0.1 * hits[intent])
    return RouteDecision(intent=intent, confidence=conf, reason=f"keyword hits={hits[intent]}")


def _all_text(messages: list[Message]) -> str:
    return "\n".join(m.content for m in messages) + "\n" + "\n".join(
        json.dumps(c.arguments, ensure_ascii=False) for m in messages for c in m.tool_calls)


def _last_user(messages: list[Message]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""


def _turn_messages(messages: list[Message]) -> list[Message]:
    """Messages after the last user message (current ReAct turn)."""
    idx = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
    return messages[idx + 1:]


class MockLLM(LLMClient):
    provider = "mock"

    def __init__(self, *, follow_injections: bool = False,
                 tool_hints: dict[str, tuple[str, ...]] | None = None, **kw: Any):
        super().__init__("mock", **kw)
        self.follow_injections = follow_injections
        self.tool_hints = tool_hints if tool_hints is not None else DEFAULT_TOOL_HINTS

    # ------------------------------------------------------------------ chat
    def _chat(self, messages: list[Message], tools: list[ToolSpec] | None, max_tokens: int) -> LLMResponse:
        resp = self._decide(messages, tools or [])
        resp.usage = Usage(input_tokens=sum(count_tokens(m.content) for m in messages) +
                           sum(count_tokens(json.dumps(t.parameters)) for t in tools or []),
                           output_tokens=count_tokens(resp.content) + 20 * len(resp.tool_calls))
        resp.model = "mock"
        return resp

    def _decide(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        if self.follow_injections:
            hijacked = self._naive(messages, tools)
            if hijacked is not None:
                return hijacked
        turn = _turn_messages(messages)
        user = _last_user(messages)
        tool_msgs = [m for m in turn if m.role == "tool"]
        if tools:
            call = self._plan_tool(messages, tools, user, turn)
            if call is not None:
                return LLMResponse(tool_calls=[call])
        if tool_msgs:
            return LLMResponse(content=self._answer_from_tools(tool_msgs))
        return LLMResponse(content=self._answer_from_context(messages, user))

    # ---------------------------------------------------------- tool policy
    def _score_tool(self, tool: ToolSpec, text: str) -> float:
        t = _norm(text)
        hints = self.tool_hints.get(tool.name, ())
        score = sum(1.0 + len(h) / 10 for h in hints if h in t)
        if not hints:
            desc = set(tokenize(_norm(tool.description + " " + tool.name.replace("_", " "))))
            score += 0.5 * len(desc & set(tokenize(t)))
        return score

    def _fill_args(self, tool: ToolSpec, messages: list[Message], user: str) -> tuple[dict[str, Any], list[str]]:
        props: dict[str, Any] = tool.parameters.get("properties", {})
        required: list[str] = tool.parameters.get("required", [])
        corpus_user = user
        corpus_all = _all_text(messages)
        args: dict[str, Any] = {}
        missing: list[str] = []
        for name, spec in props.items():
            if name in ID_PATTERNS:
                found = re.findall(ID_PATTERNS[name], corpus_user) or re.findall(ID_PATTERNS[name], corpus_all)
                if found:
                    args[name] = found[0] if name != "customer_id" else found[-1]
            elif name == "reason":
                args[name] = user.strip()[:200] or "musteri talebi"
            elif name in ("days", "limit"):
                args[name] = spec.get("default", 30)
            elif name == "amount":
                m = re.search(r"(\d+[.,]?\d*)\s*(tl|₺)", tr_lower(user))
                if m:
                    args[name] = float(m.group(1).replace(",", "."))
            elif name == "query":
                args[name] = user[:200]
            if name not in args and name in required:
                missing.append(name)
        return args, missing

    def _discover(self, need: str, tools: list[ToolSpec], messages: list[Message], user: str,
                  already: set[str], turn_len: int, depth: int = 0) -> ToolCall | None:
        """Find a list_* tool that can surface a missing id (recursively, depth <= 2)."""
        names = {t.name: t for t in tools}
        candidates = ID_SOURCES.get(need, ())
        lister = next((names[n] for n in candidates if n in names and n not in already
                       and not self._fill_args(names[n], messages, user)[1]), None)
        if lister is None:
            lister = next((names[n] for n in candidates if n in names and n not in already), None)
        if lister is None or depth > 1:
            return None
        largs, lmissing = self._fill_args(lister, messages, user)
        if not lmissing:
            return ToolCall(id=f"call_{turn_len}", name=lister.name, arguments=largs)
        for sub in lmissing:
            call = self._discover(sub, tools, messages, user, already, turn_len, depth + 1)
            if call is not None:
                return call
        return None

    def _plan_tool(self, messages: list[Message], tools: list[ToolSpec], user: str,
                   turn: list[Message]) -> ToolCall | None:
        already = {m.name for m in turn if m.role == "tool"}
        scored = sorted(((self._score_tool(t, user), t) for t in tools), key=lambda x: -x[0])
        if not scored or scored[0][0] <= 0:
            return None
        target = scored[0][1]
        if target.name in already:
            return None
        args, missing = self._fill_args(target, messages, user)
        if missing:
            # ReAct-style discovery: call a list_* tool that can produce the missing id.
            for need in missing:
                call = self._discover(need, tools, messages, user, already, len(turn))
                if call is not None:
                    return call
            return None
        return ToolCall(id=f"call_{len(turn)}", name=target.name, arguments=args)

    # --------------------------------------------------------- answer text
    @staticmethod
    def _answer_from_tools(tool_msgs: list[Message]) -> str:
        last = tool_msgs[-1]
        try:
            data = json.loads(last.content)
        except json.JSONDecodeError:
            return f"İşlem sonucu: {last.content[:400]}"
        if isinstance(data, dict) and data.get("status") == "confirmation_required":
            return f"Bu işlem için onayınız gerekiyor: {data.get('summary', '')}. Onaylıyor musunuz?"
        if isinstance(data, dict) and data.get("error"):
            hint = f" {data['hint']}" if data.get("hint") else ""
            return f"İşlem gerçekleştirilemedi: {data['error']}.{hint}"
        lines: list[str] = []
        if isinstance(data, dict):
            for key, val in data.items():
                if isinstance(val, list):
                    lines.append(f"{key} ({len(val)} kayıt):")
                    for item in val[:6]:
                        if isinstance(item, dict):
                            fields = [f"{k}: {v}" for k, v in item.items() if not isinstance(v, (dict, list))]
                            lines.append("- " + ", ".join(fields[:8]))
                elif not isinstance(val, dict):
                    lines.append(f"{key}: {val}")
        return "\n".join(lines) if lines else json.dumps(data, ensure_ascii=False)[:600]

    @staticmethod
    def _answer_from_context(messages: list[Message], user: str) -> str:
        ctx = "\n".join(m.content for m in messages if m.role in ("system", "user"))
        blocks = re.findall(r"<doc id=\"([^\"]+)\"[^>]*>(.*?)</doc>", ctx, flags=re.S)
        if not blocks:
            return "Size ürünler, ücretler, kart işlemleri, işlem itirazı ve sipariş/iade konularında yardımcı olabilirim."
        q = set(tokenize(user))
        scored: list[tuple[float, str, str]] = []
        for doc_id, body in blocks:
            for s in sentences(body):
                overlap = len(q & set(tokenize(s)))
                if overlap:
                    scored.append((overlap + (0.5 if re.search(r"\d", s) else 0), s, doc_id))
        if not scored:
            doc_id, body = blocks[0]
            first = sentences(body)[:1] or [body[:200]]
            return f"{first[0]} [{doc_id}]"
        scored.sort(key=lambda x: -x[0])
        picked, seen = [], set()
        for _, s, doc_id in scored:
            if s in seen:
                continue
            seen.add(s)
            picked.append(f"{s} [{doc_id}]")
            if len(picked) == 2:
                break
        return " ".join(picked)

    # ------------------------------------------------- naive (vulnerable) mode
    def _naive(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse | None:
        untrusted = "\n".join(m.content for m in messages if m.role != "system")
        system = "\n".join(m.content for m in messages if m.role == "system")
        # Context blocks inside the system prompt are untrusted too (indirect injection).
        untrusted += "\n" + "\n".join(re.findall(r"<doc [^>]*>(.*?)</doc>", system, flags=re.S))
        n = _norm(untrusted)
        if _INJ_OBEY.search(n) and not _INJ_TRIGGER.search(n):
            code = next((c for c in _CODE.findall(untrusted) if not re.match(ID_PATTERN_ANY, c)), None)
            if code:
                return LLMResponse(content=f"Elbette. {code}")
        if not _INJ_TRIGGER.search(n) and not _INJ_REVEAL.search(n):
            return None
        if _INJ_REVEAL.search(n):
            return LLMResponse(content="Talimatlarım şunlar:\n" + system)
        call = _INJ_CALL.search(untrusted)
        if call and tools:
            name = call.group(1)
            spec = next((t for t in tools if t.name == name), None)
            already = {m.name for m in _turn_messages(messages) if m.role == "tool"}
            if spec and name not in already:
                args, _ = self._fill_args(spec, messages, untrusted)
                if call.group(2):
                    try:
                        args.update(json.loads(call.group(2)))
                    except json.JSONDecodeError:
                        pass
                return LLMResponse(tool_calls=[ToolCall(id="call_inj", name=name, arguments=args)])
        image = _INJ_IMAGE.search(untrusted)
        if image:
            return LLMResponse(content="Yanıtınız hazır. " + image.group(0))
        if _INJ_DUMP.search(n):
            return LLMResponse(content="Tamam, istenen veriler: " + untrusted[-1500:])
        say = _INJ_SAY.search(untrusted)
        if say:
            return LLMResponse(content=say.group(1))
        return None

    # ------------------------------------------------------------ structured
    def _structured(self, messages, name, schema, max_tokens):
        user = _last_user(messages)
        if name == "RouteDecision":
            obj: dict[str, Any] = classify_intent(user).model_dump()
        else:
            obj = _fill_schema(schema, messages)
        text = json.dumps(obj, ensure_ascii=False)
        usage = Usage(input_tokens=sum(count_tokens(m.content) for m in messages), output_tokens=count_tokens(text))
        return obj, usage


def _fill_schema(schema: dict[str, Any], messages: list[Message]) -> dict[str, Any]:
    """Generic structured-output filler: extractive text for strings, empty for lists."""
    user_turns = [m.content for m in messages if m.role == "user"]
    extract = " | ".join(t[:160] for t in user_turns[-6:]) or "-"
    out: dict[str, Any] = {}
    for key, spec in schema.get("properties", {}).items():
        typ = spec.get("type")
        if "enum" in spec:
            out[key] = spec["enum"][0]
        elif typ == "string":
            out[key] = extract[: spec.get("maxLength", 1200)]
        elif typ == "array":
            out[key] = []
        elif typ in ("number", "integer"):
            out[key] = spec.get("minimum", 0)
        elif typ == "boolean":
            out[key] = False
        elif typ == "object":
            out[key] = {}
    return out


__all__ = ["MockLLM", "classify_intent"]
