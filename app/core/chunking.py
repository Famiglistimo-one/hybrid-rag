"""
Smart text chunking with overlap.

Strategy:
  1. Split on natural paragraph/sentence boundaries first.
  2. If a segment exceeds chunk_size, hard-split it.
  3. Maintain overlap between consecutive chunks for context continuity.
"""
from __future__ import annotations

import re
from typing import List


def split_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[str]:
    """
    Split *text* into overlapping chunks.

    Returns a list of non-empty string chunks.
    """
    # Normalise whitespace
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not text:
        return []

    # Split on paragraph breaks first, then sentence breaks
    paragraphs = re.split(r"\n{2,}", text)
    sentences: List[str] = []
    for para in paragraphs:
        # Split Chinese/English sentences
        parts = re.split(r"(?<=[。！？.!?])\s*", para)
        sentences.extend(p.strip() for p in parts if p.strip())

    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        # If a single sentence exceeds chunk_size, hard-split it
        if len(sentence) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(sentence), chunk_size - chunk_overlap):
                piece = sentence[i : i + chunk_size]
                if piece.strip():
                    chunks.append(piece.strip())
            continue

        if len(current) + len(sentence) + 1 > chunk_size:
            if current:
                chunks.append(current.strip())
            # Carry over the overlap tail from the previous chunk
            overlap_start = max(0, len(current) - chunk_overlap)
            current = current[overlap_start:] + " " + sentence
        else:
            current = (current + " " + sentence).strip()

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if len(c) >= 5]
