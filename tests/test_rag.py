import numpy as np
import pytest

from finagent.config import DATA_DIR, Settings
from finagent.rag.bm25 import BM25Index
from finagent.rag.chunking import load_corpus
from finagent.rag.embeddings import HashingEmbedder
from finagent.rag.hybrid import reciprocal_rank_fusion
from finagent.rag.models import Chunk, RetrievedChunk
from finagent.rag.retriever import build_retriever
from finagent.textutil import tokenize, tr_lower


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(DATA_DIR)


@pytest.fixture(scope="module")
def retriever(corpus):
    return build_retriever(Settings(_env_file=None), chunks=corpus)


def test_turkish_lowercase_and_stemming():
    assert tr_lower("İADE ISPARTA") == "iade ısparta"
    assert tokenize("Kartımın aidatını") == tokenize("kartım aidatı")  # F6 prefix stemming


def test_corpus_has_all_source_types(corpus):
    types = {c.doc_type for c in corpus}
    assert {"product_doc", "policy", "fee_tariff", "complaint"} <= types
    assert len({c.id for c in corpus}) == len(corpus), "chunk ids must be unique"


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(256)
    a, b = e.embed(["Gold kart aidatı"]), e.embed(["Gold kart aidatı"])
    assert np.allclose(a, b) and np.isclose(np.linalg.norm(a), 1.0, atol=1e-5)


def test_rrf_rewards_agreement():
    def rc(i):
        return RetrievedChunk(chunk=Chunk(id=i, doc_id="d", title="t", source="s", doc_type="x", content=i), score=1)

    fused = reciprocal_rank_fusion([[rc("a"), rc("b")], [rc("b"), rc("c")]])
    assert fused[0].chunk.id == "b"


def test_bm25_finds_fee_row(corpus):
    hits = BM25Index(corpus).search("Platinum kart yıllık aidat", k=3)
    assert any(h.chunk.id == "ucret_tarifesi#F003" for h in hits)


@pytest.mark.parametrize("query,expected_prefix", [
    ("Gold kartın yıllık aidatı ne kadar?", "ucret_tarifesi#F002"),
    ("İşleme itiraz süresi kaç gün?", "islem_itirazi_politikasi#"),
    ("Puan mağazasından aldığım ürünü kaç gün içinde iade edebilirim?", "puan_magazasi_siparis_iade#"),
    ("EFT saat kaçta yapılır", "hesap_ve_para_transferi#"),
])
def test_hybrid_top5_contains_answer(retriever, query, expected_prefix):
    ids = [r.chunk.id for r in retriever.retrieve(query, k=5)]
    assert any(i.startswith(expected_prefix) for i in ids), ids


def test_doc_type_filter(retriever):
    hits = retriever.retrieve("kart aidatı", k=5, doc_types=["fee_tariff"])
    assert hits and all(h.chunk.doc_type == "fee_tariff" for h in hits)
