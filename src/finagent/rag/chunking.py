"""Loaders + chunkers for the three source types: markdown docs, fee tariff CSV, complaint JSONL."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from finagent.rag.models import Chunk
from finagent.textutil import count_tokens, sentences

_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)
_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    m = _FRONT_MATTER.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[m.end():]


def _window(sents: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    """Greedy sentence packing with sentence-level overlap."""
    out: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for s in sents:
        t = count_tokens(s)
        if cur and cur_tok + t > max_tokens:
            out.append(" ".join(cur))
            keep: list[str] = []
            kept = 0
            for prev in reversed(cur):
                kept += count_tokens(prev)
                if kept > overlap_tokens:
                    break
                keep.insert(0, prev)
            cur, cur_tok = keep, sum(count_tokens(x) for x in keep)
        cur.append(s)
        cur_tok += t
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_markdown(path: Path, max_tokens: int = 220, overlap_tokens: int = 40) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    meta, body = _front_matter(raw)
    doc_id = path.stem
    title = meta.get("title", doc_id)
    sections: list[tuple[str, list[str]]] = []
    trail: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf and "".join(buf).strip():
            sections.append((" > ".join(trail[1:]) if len(trail) > 1 else (trail[0] if trail else ""), list(buf)))
        buf.clear()

    for line in body.splitlines():
        h = _HEADING.match(line)
        if h:
            flush()
            level = len(h.group(1))
            trail[:] = trail[: level - 1] + [h.group(2).strip()]
        else:
            buf.append(line)
    flush()

    chunks: list[Chunk] = []
    for section, lines in sections:
        for piece in _window(sentences("\n".join(lines)), max_tokens, overlap_tokens):
            chunks.append(Chunk(
                id=f"{doc_id}#{len(chunks)}", doc_id=doc_id, title=title, source=f"data/docs/{path.name}",
                doc_type=meta.get("doc_type", "product_doc"), section=section, content=piece,
                metadata={"valid_from": meta.get("valid_from")},
            ))
    return chunks


def chunk_fee_tariff(path: Path) -> list[Chunk]:
    """One chunk per tariff row - fee questions need exact-row precision."""
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            content = (f"Ürün: {row['urun']}. İşlem: {row['islem']}. Kanal: {row['kanal']}. "
                       f"Ücret: {row['ucret']}. Açıklama: {row['aciklama']} Geçerlilik: {row['gecerlilik']}.")
            chunks.append(Chunk(
                id=f"ucret_tarifesi#{row['id']}", doc_id="ucret_tarifesi", title="DemoBank Ücret Tarifesi",
                source=f"data/fees/{path.name}", doc_type="fee_tariff", section=row["urun"], content=content,
                metadata={"fee_id": row["id"], "product": row["urun"], "valid_from": row["gecerlilik"]},
            ))
    return chunks


def chunk_complaints(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            content = (f"Şikâyet {r['id']} ({r['tarih']}, {r['kategori']}): {r['ozet']} "
                       f"Çözüm: {r['cozum']} Sonuç: {r['sonuc']}, {r['sure_gun']} günde kapandı.")
            chunks.append(Chunk(
                id=f"sikayet#{r['id']}", doc_id="sikayet_kayitlari", title="Şikâyet Kayıtları (anonim)",
                source=f"data/complaints/{path.name}", doc_type="complaint", section=r["kategori"],
                content=content, metadata={"category": r["kategori"], "outcome": r["sonuc"]},
            ))
    return chunks


def load_corpus(data_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for md in sorted((data_dir / "docs").glob("*.md")):
        chunks += chunk_markdown(md)
    for csv_path in sorted((data_dir / "fees").glob("*.csv")):
        chunks += chunk_fee_tariff(csv_path)
    for jl in sorted((data_dir / "complaints").glob("*.jsonl")):
        chunks += chunk_complaints(jl)
    return chunks
