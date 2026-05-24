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

Without `COHERE_API_KEY`, the wrappers fall back to a deterministic mock backend so the demo and eval still run end-to-end (useful for CI and offline iteration). With a key set, calls go to the real Cohere API. Trial keys are rate-limited to 10 req/min — the eval script auto-throttles when a key is present (override with `EVAL_THROTTLE_SECS=0`).

## Eval results

10 queries against the 10-doc corpus, single gold doc per query.

**Real Cohere API** (`embed-english-v3.0` + `rerank-english-v3.0`):

```
embeddings-only   hit@1=0.70  hit@3=1.00
embeddings+rerank hit@1=0.90  hit@3=1.00
```

Embedding recall is strong — the right doc is in the top 3 every time — but it lands first only 70% of the time. Rerank promotes it to rank 1 on 2 of the 3 near-misses, lifting hit@1 to 0.90.

**Mock backend** (deterministic, offline):

```
embeddings-only   hit@1=0.30  hit@3=0.70
embeddings+rerank hit@1=0.70  hit@3=0.70
```

Same qualitative pattern: rerank reorders the recall set so the gold doc lands first more often.

Run `python scripts/run_eval.py` to reproduce.

## Notes

- Designed as a tiny, isolated proving ground for the Cohere stack — not a framework.
- Real-API mode uses the official `cohere` SDK; mock mode requires no network.
