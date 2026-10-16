"""Small text helpers shared by retrieval, guardrails and the mock LLM."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_TR_UPPER_MAP = str.maketrans({"I": "ı", "İ": "i"})
_WORD_RE = re.compile(r"[0-9a-zçğıöşü]+", re.IGNORECASE)

TR_STOPWORDS = frozenset(
    """
    acaba ama ancak artık aslında az bana bazı belki ben beni benim bile bir biri birkaç birşey biz bize
    bizi bizim bu buna bunda bundan bunu bunun burada çok çünkü da daha de defa diye eğer en gibi hem
    hep hepsi her hiç için ile ise kez ki kim mi mu mü mı nasıl ne neden nerde nerede nereye niçin niye
    o sanki şey siz şu tüm ve veya ya yani olarak olan olur var yok nedir midir mıdır ben benim lütfen
    """.split()
)


def tr_lower(text: str) -> str:
    """Turkish-aware lowercasing (I -> ı, İ -> i) plus NFKC normalisation."""
    text = unicodedata.normalize("NFKC", text)
    return text.translate(_TR_UPPER_MAP).lower()


def strip_accents_tr(text: str) -> str:
    """Fold Turkish characters to ASCII; used for robust keyword matching only."""
    return text.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))


def tokenize(text: str, *, stem: int | None = 6, drop_stopwords: bool = True) -> list[str]:
    """Tokenizer for Turkish BM25.

    Turkish is agglutinative ("kartımın", "kartınızı", "kartlar"), so a crude but
    effective trick is prefix truncation (F5/F6 stemming) - it recovers most of the
    recall a real morphological analyser gives, at zero cost.
    """
    words = _WORD_RE.findall(tr_lower(text))
    out: list[str] = []
    for w in words:
        if drop_stopwords and w in TR_STOPWORDS:
            continue
        if stem and not w.isdigit() and len(w) > stem:
            w = w[:stem]
        out.append(w)
    return out


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # pragma: no cover - tiktoken optional
        return None


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is None:
        return max(1, len(text) // 4)
    return len(enc.encode(text, disallowed_special=()))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" -*#\t") for p in parts if len(p.strip()) > 3]
