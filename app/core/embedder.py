"""
Dense embedding — wraps sentence-transformers with singleton pattern.
Uses BAAI/bge-small-zh-v1.5 by default: 95 MB, strong Chinese+English.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import get_settings


@lru_cache(maxsize=1)
def get_embedder() -> "Embedder":
    return Embedder()


class Embedder:
    def __init__(self):
        model_name = get_settings().embedding_model
        print(f"[Embedder] Loading '{model_name}' ...")
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Ready — dim={self.dim}")

    def embed(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalised embeddings, shape (N, dim)."""
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )

    def embed_one(self, text: str) -> np.ndarray:
        """Return L2-normalised embedding, shape (dim,)."""
        return self.embed([text])[0]
