"""Cohere Rerank v3 wrapper with a deterministic mock fallback."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

RERANK_MODEL = "rerank-english-v3.0"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class RerankHit:
    index: int
    score: float


def _use_real_api() -> bool:
    return bool(os.environ.get("COHERE_API_KEY"))


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _mock_score(query: str, doc: str) -> float:
    q = _tokens(query)
    d = _tokens(doc)
    if not q or not d:
        return 0.0
    overlap = q & d
    # Token-overlap F1 — a stronger lexical signal than the hashed embedding,
    # so it mimics rerank's job of re-scoring with a more discriminating model.
    precision = len(overlap) / len(d)
    recall = len(overlap) / len(q)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _cohere_rerank(query: str, documents: list[str], top_n: int) -> list[RerankHit]:
    import cohere

    client = cohere.ClientV2(os.environ["COHERE_API_KEY"])
    resp = client.rerank(
        model=RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=top_n,
    )
    return [RerankHit(index=r.index, score=r.relevance_score) for r in resp.results]


def rerank(query: str, documents: list[str], top_n: int | None = None) -> list[RerankHit]:
    top_n = top_n if top_n is not None else len(documents)
    if _use_real_api():
        return _cohere_rerank(query, documents, top_n)
    scored = [RerankHit(index=i, score=_mock_score(query, d)) for i, d in enumerate(documents)]
    scored.sort(key=lambda h: h.score, reverse=True)
    return scored[:top_n]
