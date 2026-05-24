"""Compute precision@k on a small labeled eval set, with and without rerank."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cohere_rerank_search import Retriever  # noqa: E402
from cohere_rerank_search.retriever import Doc  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def hit_at_k(results, relevant: set[str], k: int) -> float:
    top_ids = {r.doc.id for r in results[:k]}
    return 1.0 if top_ids & relevant else 0.0


def evaluate(retriever: Retriever, queries: list[dict], rerank: bool) -> dict[int, float]:
    ks = [1, 3]
    totals = {k: 0.0 for k in ks}
    for q in queries:
        results = retriever.search(q["query"], k=max(ks), rerank=rerank)
        relevant = set(q["relevant"])
        for k in ks:
            totals[k] += hit_at_k(results, relevant, k)
    return {k: totals[k] / len(queries) for k in ks}


def main() -> None:
    docs = [Doc(**d) for d in load_jsonl(ROOT / "data" / "corpus.jsonl")]
    queries = load_jsonl(ROOT / "data" / "eval.jsonl")
    retriever = Retriever(docs)

    mode = "REAL Cohere API" if os.environ.get("COHERE_API_KEY") else "MOCK backend"
    print(f"Backend: {mode}")
    print(f"Corpus:  {len(docs)} docs   Queries: {len(queries)}")

    baseline = evaluate(retriever, queries, rerank=False)
    reranked = evaluate(retriever, queries, rerank=True)

    print(f"\nembeddings-only   hit@1={baseline[1]:.2f}  hit@3={baseline[3]:.2f}")
    print(f"embeddings+rerank hit@1={reranked[1]:.2f}  hit@3={reranked[3]:.2f}")


if __name__ == "__main__":
    main()
