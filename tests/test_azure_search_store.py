"""Azure AI Search store - offline unit tests with a fake SearchClient."""

import numpy as np
import pytest

pytest.importorskip("azure.search.documents")

from finagent.rag.models import Chunk  # noqa: E402
from finagent.rag.stores.azure_search import AzureSearchStore  # noqa: E402


class FakeClient:
    def __init__(self):
        self.docs = []
        self.last_kwargs = None

    def merge_or_upload_documents(self, documents):
        self.docs += documents

    def search(self, **kwargs):
        self.last_kwargs = kwargs
        return [{**d, "@search.score": 0.03, "@search.reranker_score": 2.5} for d in self.docs]


class FakeIndexClient:
    def create_or_update_index(self, index):
        self.index = index


@pytest.fixture()
def store():
    s = AzureSearchStore.__new__(AzureSearchStore)
    s.index_name, s.dim, s.semantic, s.analyzer = "t", 4, True, "tr.microsoft"
    s.client, s.index_client = FakeClient(), FakeIndexClient()
    return s


def test_upsert_maps_ids_and_roundtrips(store):
    c = Chunk(id="ucret_tarifesi#F002", doc_id="ucret_tarifesi", title="T", source="s",
              doc_type="fee_tariff", content="Gold aidat 1.250 TL")
    store.upsert([c], np.ones((1, 4), dtype=np.float32))
    assert store.client.docs[0]["id"] == "ucret_tarifesi__F002"
    hits = store.hybrid_search("gold aidat", np.ones(4), k=3, doc_types=["fee_tariff"])
    assert hits[0].chunk.id == "ucret_tarifesi#F002"
    assert hits[0].scores["azure_semantic"] == 2.5
    assert store.client.last_kwargs["query_type"] == "semantic"
    assert "search.in(doc_type" in store.client.last_kwargs["filter"]
