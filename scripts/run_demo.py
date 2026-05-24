"""End-to-end demo: index the sample corpus, run one query both ways."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cohere_rerank_search import Retriever  # noqa: E402
from cohere_rerank_search.retriever import Doc  # noqa: E402


def load_corpus(path: Path) -> list[Doc]:
    return [Doc(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def print_results(label: str, results) -> None:
    print(f"\n{label}")
    for rank, r in enumerate(results, start=1):
        snippet = r.doc.text[:80].replace("\n", " ")
        print(f"  {rank}. [{r.doc.id:>20}] score={r.score:+.3f}  {snippet}")


def main() -> None:
    docs = load_corpus(ROOT / "data" / "corpus.jsonl")
    retriever = Retriever(docs)
    query = "How are the project teams organized and what do we have to deliver?"
    mode = "REAL Cohere API" if os.environ.get("COHERE_API_KEY") else "MOCK backend"
    print(f"Backend: {mode}")
    print(f"Query:   {query}")
    print_results("Embeddings only (top 5):", retriever.search(query, k=5))
    print_results("Embeddings + rerank (top 5):", retriever.search(query, k=5, rerank=True))


if __name__ == "__main__":
    main()
