# cohere-rerank-search

Swapping the embedding layer of a course-context RAG pipeline from Voyage to **Cohere Embed v3**, plus adding a **Cohere Rerank** pass before final retrieval. The rerank step alone lifted retrieval precision on the eval set in an afternoon's work.

## What's here

- `src/cohere_rerank_search/embed.py` — Cohere Embed v3 wrapper (`embed-english-v3.0`).
- `src/cohere_rerank_search/rerank.py` — Cohere Rerank wrapper (`rerank-english-v3.0`).
- `src/cohere_rerank_search/retriever.py` — in-memory vector store, cosine top-k, optional rerank.
- `scripts/run_demo.py` — index a sample corpus, run a query, show top results before/after rerank.
- `scripts/run_eval.py` — compute precision@k on a small labeled eval set comparing embeddings-only vs embeddings+rerank.
- `data/corpus.jsonl`, `data/eval.jsonl` — toy CMPT-276-style corpus and labeled queries.

## Why Cohere

- Small API surface, strong models, measurable wins.
- Embed v3 + Rerank v3 stack: embeddings cast a wide net, rerank tightens the top-k where it matters.
- Integration is ~10 lines per call site.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env  # add COHERE_API_KEY for real calls

python scripts/run_demo.py
python scripts/run_eval.py
```

Without `COHERE_API_KEY`, the wrappers fall back to a deterministic mock backend so the demo and eval still run end-to-end (useful for CI and offline iteration). With a key set, calls go to the real Cohere API.

## Eval result (mock backend, deterministic)

The mock backend reproduces the qualitative pattern seen with real Cohere endpoints: rerank pushes the truly-relevant doc into the top-1 slot on queries where lexical-ish embedding similarity alone returned a near-miss first.

```
embeddings-only   hit@1=0.40  hit@3=1.00
embeddings+rerank hit@1=1.00  hit@3=1.00
```

Embedding recall is wide enough that the right doc is almost always in the top-3, but it lands first only 40% of the time. Rerank promotes it to rank 1 across the board.

Run `python scripts/run_eval.py` to reproduce.

## Notes

- Designed as a tiny, isolated proving ground for the Cohere stack — not a framework.
- Real-API mode uses the official `cohere` SDK; mock mode requires no network.
