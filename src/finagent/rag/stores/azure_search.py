"""Azure AI Search backend.

Unlike pgvector, Azure AI Search does BM25 + HNSW fusion (RRF) server-side and can
apply its semantic ranker on top, so `native_hybrid = True` and the retriever
skips the in-process BM25 / RRF stages.
"""

from __future__ import annotations

import json

import numpy as np

from finagent.rag.models import Chunk, RetrievedChunk
from finagent.rag.stores.base import VectorStore

SEMANTIC_CONFIG = "finagent-semantic"
VECTOR_PROFILE = "finagent-hnsw-profile"


class AzureSearchStore(VectorStore):
    name = "azure_search"
    native_hybrid = True

    def __init__(self, endpoint: str, api_key: str, index: str, dim: int, semantic: bool = True,
                 analyzer: str = "tr.microsoft"):
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient

        cred = AzureKeyCredential(api_key)
        self.index_name = index
        self.dim = dim
        self.semantic = semantic
        self.analyzer = analyzer
        self.index_client = SearchIndexClient(endpoint, cred)
        self.client = SearchClient(endpoint, index, cred)

    # ------------------------------------------------------------------ index
    def ensure_index(self, recreate: bool = False) -> None:
        from azure.search.documents.indexes.models import (
            HnswAlgorithmConfiguration, HnswParameters, SearchableField, SearchField, SearchFieldDataType,
            SearchIndex, SemanticConfiguration, SemanticField, SemanticPrioritizedFields, SemanticSearch,
            SimpleField, VectorSearch, VectorSearchProfile,
        )

        if recreate:
            try:
                self.index_client.delete_index(self.index_name)
            except Exception:  # noqa: BLE001 - index may not exist
                pass
        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
            SimpleField(name="doc_id", type=SearchFieldDataType.String, filterable=True),
            SearchableField(name="title", type=SearchFieldDataType.String, analyzer_name=self.analyzer),
            SearchableField(name="section", type=SearchFieldDataType.String, analyzer_name=self.analyzer),
            SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name=self.analyzer),
            SimpleField(name="source", type=SearchFieldDataType.String),
            SimpleField(name="doc_type", type=SearchFieldDataType.String, filterable=True, facetable=True),
            SimpleField(name="metadata", type=SearchFieldDataType.String),
            SearchField(name="embedding", type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                        searchable=True, vector_search_dimensions=self.dim,
                        vector_search_profile_name=VECTOR_PROFILE),
        ]
        vector_search = VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw", parameters=HnswParameters(metric="cosine"))],
            profiles=[VectorSearchProfile(name=VECTOR_PROFILE, algorithm_configuration_name="hnsw")],
        )
        semantic = SemanticSearch(configurations=[SemanticConfiguration(
            name=SEMANTIC_CONFIG,
            prioritized_fields=SemanticPrioritizedFields(
                title_field=SemanticField(field_name="title"),
                content_fields=[SemanticField(field_name="content")],
                keywords_fields=[SemanticField(field_name="section")]),
        )])
        index = SearchIndex(name=self.index_name, fields=fields, vector_search=vector_search,
                            semantic_search=semantic)
        self.index_client.create_or_update_index(index)

    # ----------------------------------------------------------------- write
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.ensure_index()
        docs = [{
            "id": c.id.replace("#", "__"),  # '#' is not allowed in Azure Search keys
            "doc_id": c.doc_id, "title": c.title, "section": c.section, "content": c.content,
            "source": c.source, "doc_type": c.doc_type,
            "metadata": json.dumps(c.metadata, ensure_ascii=False), "embedding": v.tolist(),
        } for c, v in zip(chunks, vectors)]
        for i in range(0, len(docs), 500):
            self.client.merge_or_upload_documents(documents=docs[i:i + 500])

    # ------------------------------------------------------------------ read
    @staticmethod
    def _to_chunk(doc: dict) -> Chunk:
        return Chunk(id=doc["id"].replace("__", "#"), doc_id=doc["doc_id"], title=doc["title"],
                     section=doc.get("section") or "", content=doc["content"], source=doc["source"],
                     doc_type=doc["doc_type"], metadata=json.loads(doc.get("metadata") or "{}"))

    @staticmethod
    def _filter(doc_types: list[str] | None) -> str | None:
        return f"search.in(doc_type, '{','.join(doc_types)}', ',')" if doc_types else None

    def search(self, vector, k, doc_types=None):
        from azure.search.documents.models import VectorizedQuery

        res = self.client.search(
            search_text=None, top=k, filter=self._filter(doc_types),
            vector_queries=[VectorizedQuery(vector=vector.tolist(), k_nearest_neighbors=k, fields="embedding")],
        )
        return [RetrievedChunk(chunk=self._to_chunk(d), score=float(d["@search.score"]),
                               scores={"dense": float(d["@search.score"])}) for d in res]

    def hybrid_search(self, query, vector, k, doc_types=None):
        from azure.search.documents.models import VectorizedQuery

        kwargs = {}
        if self.semantic:
            kwargs = dict(query_type="semantic", semantic_configuration_name=SEMANTIC_CONFIG)
        res = self.client.search(
            search_text=query, top=k, filter=self._filter(doc_types),
            vector_queries=[VectorizedQuery(vector=vector.tolist(), k_nearest_neighbors=50, fields="embedding")],
            **kwargs,
        )
        out = []
        for d in res:
            rrf = float(d["@search.score"])
            sem = d.get("@search.reranker_score")
            score = float(sem) if sem is not None else rrf
            out.append(RetrievedChunk(chunk=self._to_chunk(d), score=score,
                                      scores={"azure_rrf": rrf, **({"azure_semantic": float(sem)} if sem else {})}))
        return out

    def all_chunks(self):
        return [self._to_chunk(d) for d in self.client.search(search_text="*", top=1000)]
