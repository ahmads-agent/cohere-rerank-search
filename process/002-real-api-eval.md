# 002 — Real API eval and harder queries

## What changed
- Verified the wrappers against the live Cohere API (`embed-english-v3.0`, `rerank-english-v3.0`) using a personal trial key sourced from outside the repo.
- Expanded the eval set from 5 to 10 queries, adding lexical near-miss queries (e.g. "can I copy a friend's solution" → `academic_integrity`, not `assignment1`) so embeddings alone have something to get wrong.
- Added auto-throttling in `run_eval.py` (defaults to 7s between queries when `COHERE_API_KEY` is set) because trial keys cap at 10 req/min.
- Tightened `.gitignore` to ignore all `.env*` files except `.env.example`.

## Result
Real Cohere stack: hit@1 went from 0.70 (embeddings only) to 0.90 (embeddings + rerank). hit@3 was already saturated at 1.00. Mock backend shows the same pattern at lower absolute numbers.

## Why this matters
On the original toy eval (easy queries), real Cohere embeddings already hit@1 = 1.00, so rerank had no headroom. The harder eval surfaces the actual job of the rerank pass: reordering an already-good recall set so the right doc lands first.

## Next
- Replace toy corpus with a real subset of course materials and re-measure.
- Consider adding a hybrid recall (BM25 + embeddings) to widen the candidate pool before rerank.
