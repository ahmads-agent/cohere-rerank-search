"""Cohere Embed v3 wrapper with a deterministic mock fallback."""
from __future__ import annotations

import hashlib
import os
import re
from typing import Iterable

import numpy as np

EMBED_MODEL = "embed-english-v3.0"
EMBED_DIM = 256

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _use_real_api() -> bool:
    return bool(os.environ.get("COHERE_API_KEY"))


def _mock_embed(text: str) -> np.ndarray:
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    for tok in _TOKEN_RE.findall(text.lower()):
        h = int(hashlib.blake2b(tok.encode(), digest_size=8).hexdigest(), 16)
        idx = h % EMBED_DIM
        sign = 1.0 if (h >> 12) & 1 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def _cohere_embed(texts: list[str], input_type: str) -> list[np.ndarray]:
    import cohere

    client = cohere.ClientV2(os.environ["COHERE_API_KEY"])
    resp = client.embed(
        texts=texts,
        model=EMBED_MODEL,
        input_type=input_type,
        embedding_types=["float"],
    )
    return [np.asarray(v, dtype=np.float32) for v in resp.embeddings.float_]


def embed_documents(texts: Iterable[str]) -> list[np.ndarray]:
    texts = list(texts)
    if _use_real_api():
        return _cohere_embed(texts, input_type="search_document")
    return [_mock_embed(t) for t in texts]


def embed_query(text: str) -> np.ndarray:
    if _use_real_api():
        return _cohere_embed([text], input_type="search_query")[0]
    return _mock_embed(text)
