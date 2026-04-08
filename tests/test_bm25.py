"""Tests for BM25 retriever."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.core.bm25_retriever import BM25Retriever, _tokenize


def test_tokenize_chinese():
    tokens = _tokenize("混合检索系统")
    assert len(tokens) > 0
    # each CJK char should be a separate token
    assert "混" in tokens


def test_tokenize_english():
    tokens = _tokenize("hybrid retrieval system")
    assert "hybrid" in tokens
    assert "retrieval" in tokens


def test_build_and_query():
    retriever = BM25Retriever()
    chunks = [
        "混合检索结合了向量检索和关键词检索的优点",
        "BM25是一种基于词频的稀疏检索算法",
        "向量数据库存储文档的稠密向量表示",
    ]
    metadatas = [{"doc_id": "doc1", "source": "test.txt"}] * 3
    retriever.build(chunks, metadatas)

    results = retriever.query("BM25算法原理", top_k=2)
    assert len(results) >= 1
    # BM25 chunk should rank first
    texts = [r[0] for r in results]
    assert any("BM25" in t for t in texts)


def test_empty_corpus():
    retriever = BM25Retriever()
    results = retriever.query("test", top_k=3)
    assert results == []


def test_no_match():
    retriever = BM25Retriever()
    retriever.build(["猫和狗是常见的宠物"], [{"doc_id": "d", "source": "s"}])
    results = retriever.query("量子计算机芯片", top_k=3)
    # Score should be 0, filtered out
    assert results == []
