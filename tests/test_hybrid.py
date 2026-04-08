"""Tests for RRF fusion logic (unit, no model loading)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from collections import defaultdict

RRF_K = 60

def rrf_fuse(dense_results, sparse_results, bm25_weight=0.3, top_k=5):
    """Standalone RRF fusion for testing."""
    rrf_scores = defaultdict(float)
    chunk_store = {}

    def add(results, weight):
        for rank, (text, meta, _) in enumerate(results):
            key = text[:120]
            rrf_scores[key] += weight * (1.0 / (RRF_K + rank + 1))
            if key not in chunk_store:
                chunk_store[key] = {"text": text, **meta}

    add(dense_results, 1.0 - bm25_weight)
    add(sparse_results, bm25_weight)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [{"text": chunk_store[k]["text"], "rrf_score": s} for k, s in ranked[:top_k]]


def _make(text):
    return (text, {"doc_id": "d", "source": "s"}, 1.0)


def test_rrf_boosts_shared():
    """A chunk appearing in both lists should rank higher."""
    shared = _make("共同出现的文档块，权重最高")
    dense_only = _make("只在向量检索中出现")
    sparse_only = _make("只在BM25检索中出现")

    dense = [shared, dense_only]
    sparse = [shared, sparse_only]

    results = rrf_fuse(dense, sparse, top_k=3)
    assert results[0]["text"] == shared[0], "Shared chunk should rank first"


def test_rrf_dedup():
    """Same text appearing twice should not produce duplicate results."""
    item = _make("重复出现的内容")
    results = rrf_fuse([item, item], [item], top_k=5)
    texts = [r["text"] for r in results]
    assert texts.count(item[0]) == 1


def test_rrf_top_k():
    dense = [_make(f"dense_{i}") for i in range(10)]
    sparse = [_make(f"sparse_{i}") for i in range(10)]
    results = rrf_fuse(dense, sparse, top_k=5)
    assert len(results) <= 5
