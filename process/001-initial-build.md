# 001 — Initial build

## Goal
Stand up a tiny, isolated proving ground for the Cohere stack — Embed v3 for recall, Rerank v3 for the final ordering — separate from the Course Context AI project so changes here can't break it.

## Decisions
- **Standalone repo**, not a branch or submodule of the chatbot project. Keeps the dependency surface small (just `cohere` + `numpy`) and the story clear.
- **Mock fallback by default.** Wrappers detect `COHERE_API_KEY` and call the real Cohere API when present; otherwise they use deterministic local scoring (hashed bag-of-words for embeddings, token-overlap F1 for rerank). This makes the eval reproducible offline and in CI, while still letting a real run hit the live models with the same code.
- **Hit@k over precision@k** in the eval. Each query has a single gold doc, so precision@3 maxes at 0.33 and obscures the win. Hit@k is the honest metric for this setup.
- **Two-stage retriever** (`recall_k=20`, then rerank to top-k) mirrors the production shape: embeddings cast wide, rerank tightens.

## Result
Mock eval: embeddings-only hit@1=0.40 → embeddings+rerank hit@1=1.00 on 5 CMPT-276-style queries over a 10-doc corpus. Real-API numbers will differ but the qualitative pattern matches what we saw on the Course Context AI eval set.

## Next
- Swap toy corpus for a real subset of course materials and re-run with `COHERE_API_KEY` set.
- Add a small CI workflow (pytest on push) once a CI provider is chosen.
