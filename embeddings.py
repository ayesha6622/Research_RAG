"""Embedding backends. Vectors are L2-normalised so inner product == cosine similarity."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np


class HashEmbedder:
    """Dependency-free bag-of-words hashing embedder. Only for offline tests / CI, not for real use."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = "hash"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class STEmbedder:
    """sentence-transformers wrapper. Handles E5/BGE style query/passage prefixes."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        low = model_name.lower()
        self.q_prefix, self.d_prefix = "", ""
        if "e5" in low:
            self.q_prefix, self.d_prefix = "query: ", "passage: "
        elif "bge" in low and "m3" not in low:
            self.q_prefix = "Represent this sentence for searching relevant passages: "

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            [self.d_prefix + t for t in texts],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            self.q_prefix + text, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)


@lru_cache(maxsize=4)
def get_embedder(model_name: str):
    if model_name == "hash":
        return HashEmbedder()
    return STEmbedder(model_name)
