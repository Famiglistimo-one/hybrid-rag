"""
Hybrid retriever: Dense Vector + BM25 fused with Reciprocal Rank Fusion (RRF).

Why RRF?
  - Each retriever returns a ranked list.
  - RRF score = Σ 1 / (k + rank_i)  where k=60 (standard constant).
  - Combining ranks (not raw scores) avoids scale mismatch between
    cosine similarity and BM25 scores.
  - Simple, parameter-free, consistently outperforms linear interpolation
    in retrieval benchmarks.

Pipeline:
  query
    ├─► Vector search  (top N)  ──┐
    └─► BM25 search    (top N)  ──┴─► RRF fusion ──► [optional Reranker] ──► top K
"""
from __future__ import annotations

from collections import defaultdict
from typing import List, Tuple, Dict

from app.config import get_settings
from app.core.embedder import get_embedder
from app.core.vector_store import get_vector_store
from app.core.bm25_retriever import get_bm25_retriever

RRF_K = 60  # standard RRF constant


def retrieve(query: str, top_k: int | None = None) -> List[Dict]:
    """
    Main retrieval entry point.

    Returns a list of dicts:
      {
        "text":     str,
        "source":   str,
        "doc_id":   str,
        "rrf_score": float,
      }
    sorted by descending RRF score.
    """
    cfg = get_settings()
    n_candidates = cfg.top_k_retrieval
    final_k = top_k or cfg.top_k_rerank

    embedder = get_embedder()
    vector_store = get_vector_store()
    bm25 = get_bm25_retriever()

    query_vec = embedder.embed_one(query).tolist()

    # ── dense retrieval ───────────────────────────────────────────────────────
    dense_results = vector_store.query(query_vec, top_k=n_candidates)
    # [(text, meta, cosine_distance), ...]

    # ── sparse retrieval ─────────────────────────────────────────────────────
    sparse_results = bm25.query(query, top_k=n_candidates)
    # [(text, meta, bm25_score), ...]

    # ── RRF fusion ────────────────────────────────────────────────────────────
    rrf_scores: Dict[str, float] = defaultdict(float)
    chunk_store: Dict[str, Dict] = {}

    def _add(results, weight: float):
        for rank, (text, meta, _) in enumerate(results):
            key = text[:120]          # dedup key
            rrf_scores[key] += weight * (1.0 / (RRF_K + rank + 1))
            if key not in chunk_store:
                chunk_store[key] = {
                    "text":    text,
                    "source":  meta.get("source", ""),
                    "doc_id":  meta.get("doc_id", ""),
                }

    bm25_weight = cfg.bm25_weight
    _add(dense_results, weight=1.0 - bm25_weight)
    _add(sparse_results, weight=bm25_weight)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    output = []
    for key, score in ranked[:final_k]:
        item = dict(chunk_store[key])
        item["rrf_score"] = round(score, 6)
        output.append(item)

    return output
