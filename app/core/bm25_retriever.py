"""
BM25 sparse retriever — in-memory, rebuilt on each process start.

BM25 captures exact keyword matches that dense vectors often miss.
Combined with vector search via RRF, it handles both semantic and
lexical queries robustly.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import List, Tuple

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    """
    Simple tokeniser: split on whitespace + punctuation,
    works for both Chinese (char-level) and English (word-level).
    """
    # Insert spaces around CJK characters for char-level tokenisation
    text = re.sub(r"([\u4e00-\u9fff])", r" \1 ", text)
    tokens = re.split(r"[\s\W]+", text.lower())
    return [t for t in tokens if t]


@lru_cache(maxsize=1)
def get_bm25_retriever() -> "BM25Retriever":
    return BM25Retriever()


class BM25Retriever:
    def __init__(self):
        self.corpus: List[str] = []
        self.metadatas: List[dict] = []
        self.bm25: BM25Okapi | None = None

    def build(self, chunks: List[str], metadatas: List[dict]) -> None:
        """(Re)build index from all chunks stored in the vector store."""
        self.corpus = chunks
        self.metadatas = metadatas
        tokenized = [_tokenize(c) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        print(f"[BM25] Index built — {len(chunks)} chunks")

    def query(self, query: str, top_k: int) -> List[Tuple[str, dict, float]]:
        """
        Return top_k results as (text, metadata, bm25_score).
        Score is raw BM25 score (higher = more relevant).
        """
        if self.bm25 is None or not self.corpus:
            return []
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            (self.corpus[i], self.metadatas[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]
