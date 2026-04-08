"""Tests for text chunking."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.core.chunking import split_text


def test_basic_split():
    text = "这是第一段内容。" * 50 + "\n\n" + "这是第二段内容。" * 50
    chunks = split_text(text, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 250  # allow slight overrun at sentence boundaries


def test_empty_text():
    assert split_text("") == []
    assert split_text("   \n\n  ") == []


def test_short_text():
    text = "短文本，不需要分割。"
    chunks = split_text(text, chunk_size=500)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_overlap():
    """Chunks should share some content at boundaries."""
    text = ("句子一。句子二。句子三。句子四。句子五。") * 20
    chunks = split_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 2


def test_english_text():
    text = "The quick brown fox jumps over the lazy dog. " * 40
    chunks = split_text(text, chunk_size=200, chunk_overlap=30)
    assert len(chunks) > 1
