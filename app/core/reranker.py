"""
Cross-encoder reranker (optional).

A cross-encoder scores (query, passage) pairs jointly — much more accurate
than bi-encoder similarity, but too slow for first-stage retrieval.
Used here as a second-stage reranker on the RRF candidate set.

Falls back gracefully if the model is unavailable or disabled.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Dict

from app.config import get_settings


@lru_cache(maxsize=1)
def get_reranker() -> "Reranker":
    return Reranker()


class Reranker:
    def __init__(self):
        model_name = get_settings().reranker_model
        self.enabled = bool(model_name)
        self.model = None

        if self.enabled:
            try:
                from sentence_transformers import CrossEncoder
                print(f"[Reranker] Loading '{model_name}' ...")
                self.model = CrossEncoder(model_name, max_length=512)
                print("[Reranker] Ready")
            except Exception as e:
                print(f"[Reranker] Failed to load — reranking disabled. ({e})")
                self.enabled = False

    def rerank(self, query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
        """
        Rerank *candidates* using cross-encoder scores.
        Each candidate must have a "text" field.
        Returns top_k items sorted by reranker score (descending).
        """
        if not self.enabled or not candidates:
            return candidates[:top_k]

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)

        for c, score in zip(candidates, scores):
            c["rerank_score"] = float(score)

        return sorted(candidates, key=lambda x: x.get("rerank_score", 0), reverse=True)[:top_k]
