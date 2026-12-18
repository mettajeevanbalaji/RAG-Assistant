"""Hybrid retrieval: BM25 keyword search + dense vector search, merged with Reciprocal Rank Fusion."""
from __future__ import annotations

import logging
import re

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, PrivateAttr
from rank_bm25 import BM25Okapi

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9₹]+(?:[.,][0-9]+)*")
_STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the to was were which with".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _doc_key(doc: Document) -> str:
    """Identity of a chunk across the two retrievers."""
    chunk_id = doc.metadata.get("chunk_id")
    return f"{doc.metadata.get('page')}-{chunk_id}" if chunk_id else doc.page_content


class BM25Retriever(BaseRetriever):
    """Keyword retriever (Okapi BM25) over LangChain Documents. Pure Python, no network."""

    docs: list[Document]
    k: int = 4
    _bm25: BM25Okapi = PrivateAttr()

    def model_post_init(self, __context) -> None:
        self._bm25 = BM25Okapi([tokenize(d.page_content) or ["_"] for d in self.docs])

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)[: self.k]
        return [self.docs[i] for i in ranked if scores[i] > 0]


class HybridRetriever(BaseRetriever):
    """Run a dense and a sparse retriever and merge the ranked lists with weighted RRF.

    score(doc) = w_dense / (rrf_k + dense_rank) + w_sparse / (rrf_k + sparse_rank)

    If the dense side fails (for example the embedding API is rate limited), the answer
    falls back to keyword results only and says so in metadata["retrieval_mode"].
    """

    dense: BaseRetriever
    sparse: BaseRetriever
    k: int = 4
    dense_weight: float = 0.5
    sparse_weight: float = 0.5
    rrf_k: int = 60

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        cfg = {"callbacks": run_manager.get_child()}
        mode = "hybrid"
        try:
            dense_docs = self.dense.invoke(query, config=cfg)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully, keep keyword search working
            log.warning("Dense retrieval failed (%s); using keyword results only.", type(exc).__name__)
            dense_docs, mode = [], "keyword_only"
        sparse_docs = self.sparse.invoke(query, config=cfg)

        fused: dict[str, dict] = {}
        for weight, label, docs in ((self.dense_weight, "dense_rank", dense_docs),
                                    (self.sparse_weight, "bm25_rank", sparse_docs)):
            for rank, doc in enumerate(docs, start=1):
                key = _doc_key(doc)
                entry = fused.setdefault(key, {"doc": doc, "score": 0.0})
                entry["score"] += weight / (self.rrf_k + rank)
                entry[label] = rank

        results = []
        for entry in sorted(fused.values(), key=lambda e: e["score"], reverse=True)[: self.k]:
            meta = dict(entry["doc"].metadata)
            meta.update(rrf_score=round(entry["score"], 5), dense_rank=entry.get("dense_rank"),
                        bm25_rank=entry.get("bm25_rank"), retrieval_mode=mode)
            results.append(Document(page_content=entry["doc"].page_content, metadata=meta))
        return results
