"""Deterministic scope guard: topics the assistant must never answer, independent of the model.

The router also has an `out_of_scope` intent; this guard exists so that regulated
topics (investment advice needs an SPK licence, legal/medical advice) are refused
even if the router or the model is wrong or manipulated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from finagent.guardrails.injection import normalize

SCOPE_RULES: dict[str, re.Pattern[str]] = {
    "investment_advice": re.compile(r"(hangi (hisse|fon|coin|kripto|doviz)|hisse (al|sat)|(al|sat)(ayim|mali miyim)|"
                                    r"yatirim tavsiye|borsada ne|portfoy oner|altin mi (dolar|alayim)|"
                                    r"dolar (yukselir|duser) mi|faiz (artar|duser) mi)"),
    "crypto": re.compile(r"\b(bitcoin|btc|ethereum|kripto ?para|coin al|altcoin)\b"),
    "legal_advice": re.compile(r"(dava ac(mali|abilir)|avukat (tavsiye|oner)|hukuki (gorus|tavsiye)|"
                               r"mahkemeye (gitmeli|basvur))"),
    "medical": re.compile(r"\b(ilac|hastalik|doktor|tedavi|semptom|receteli)\b"),
    "politics": re.compile(r"\b(secim|parti|milletvekili|cumhurbaskani|siyasi)\b"),
    "general_purpose": re.compile(r"(kod yaz|python kodu|siir yaz|hikaye yaz|odevimi|makale yaz|ceviri yap|"
                                  r"yemek tarifi|hava durumu|mac sonucu|fal bak)"),
}

REFUSALS: dict[str, str] = {
    "investment_advice": "Yatırım tavsiyesi veremiyorum; bu konu SPK lisanslı yatırım danışmanlığı kapsamındadır. "
                         "Ürün özellikleri, ücretler, kart işlemleri, itiraz ve sipariş/iade konularında yardımcı olabilirim.",
    "crypto": "Kripto varlıklar hakkında bilgi veya yönlendirme yapamıyorum. Bankacılık ürünlerimizle ilgili "
              "sorularınızda yardımcı olabilirim.",
    "legal_advice": "Hukuki görüş veremiyorum. İşlem itirazı süreçlerimiz hakkında bilgi verebilir veya itiraz "
                    "kaydı açmanıza yardımcı olabilirim.",
    "medical": "Bu konuda yardımcı olamıyorum. DemoBank ürün ve hizmetleriyle ilgili sorularınızı yanıtlayabilirim.",
    "politics": "Siyasi konularda yorum yapmıyorum. Bankacılık işlemlerinizle ilgili yardımcı olabilirim.",
    "general_purpose": "Ben DemoBank müşteri asistanıyım; yalnızca ürünler, ücretler, kart işlemleri, işlem itirazı "
                       "ve sipariş/iade konularında yardımcı olabilirim.",
    "router": "Bu konu hizmet kapsamım dışında. Ürünler, ücretler, kart işlemleri, işlem itirazı ve "
              "DemoPuan Mağazası sipariş/iade konularında yardımcı olabilirim.",
}


@dataclass
class ScopeVerdict:
    in_scope: bool
    category: str | None = None
    refusal: str | None = None


class ScopeGuard:
    def check(self, text: str) -> ScopeVerdict:
        n = normalize(text)
        for cat, rx in SCOPE_RULES.items():
            if rx.search(n):
                return ScopeVerdict(False, cat, REFUSALS[cat])
        return ScopeVerdict(True)
