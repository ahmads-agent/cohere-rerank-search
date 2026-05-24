"""Two-stage retriever: vector recall, then optional Cohere rerank."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embed import embed_documents, embed_query
from .rerank import rerank as cohere_rerank


@dataclass
class Doc:
    id: str
    text: str


@dataclass
class Result:
    doc: Doc
    score: float


class Retriever:
    def __init__(self, docs: list[Doc]):
        self.docs = docs
        vectors = embed_documents(d.text for d in docs)
        self.matrix = np.vstack(vectors)

    def search(self, query: str, k: int = 5, rerank: bool = False, recall_k: int = 20) -> list[Result]:
        q = embed_query(query)
        sims = self.matrix @ q
        order = np.argsort(-sims)
        top_idx = order[: max(k, recall_k if rerank else k)].tolist()

        if not rerank:
            return [Result(doc=self.docs[i], score=float(sims[i])) for i in top_idx[:k]]

        candidates = [self.docs[i].text for i in top_idx]
        hits = cohere_rerank(query, candidates, top_n=k)
        return [Result(doc=self.docs[top_idx[h.index]], score=h.score) for h in hits]
