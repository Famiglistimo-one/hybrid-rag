"""
Document service — orchestrates ingestion pipeline:
  load → chunk → embed → store (vector + BM25 rebuild)
"""
from __future__ import annotations

import hashlib
import os
from typing import List, Dict

from app.config import get_settings
from app.core.ingestion import load_document
from app.core.chunking import split_text
from app.core.embedder import get_embedder
from app.core.vector_store import get_vector_store
from app.core.bm25_retriever import get_bm25_retriever


def _doc_id(source: str) -> str:
    """Stable ID for a source path or URL."""
    return hashlib.md5(source.encode()).hexdigest()[:12]


def ingest(source: str) -> Dict:
    """
    Full ingestion pipeline for a file path or URL.

    Returns a summary dict with doc_id, source, chunk_count.
    """
    cfg = get_settings()
    embedder = get_embedder()
    vector_store = get_vector_store()

    doc_id = _doc_id(source)
    display_name = os.path.basename(source) if not source.startswith("http") else source

    # Load raw text
    text = load_document(source)
    if not text.strip():
        raise ValueError(f"No text extracted from '{source}'")

    # Chunk
    chunks = split_text(text, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    if not chunks:
        raise ValueError(f"No chunks produced from '{source}'")

    # Embed
    embeddings = embedder.embed(chunks).tolist()

    # Metadata per chunk
    metadatas = [{"doc_id": doc_id, "source": display_name} for _ in chunks]

    # Store in Chroma
    vector_store.add(doc_id, chunks, embeddings, metadatas)

    # Rebuild BM25 index from full corpus
    _rebuild_bm25(vector_store, get_bm25_retriever())

    return {"doc_id": doc_id, "source": display_name, "chunk_count": len(chunks)}


def delete(doc_id: str) -> Dict:
    vector_store = get_vector_store()
    deleted = vector_store.delete(doc_id)
    _rebuild_bm25(vector_store, get_bm25_retriever())
    return {"doc_id": doc_id, "deleted_chunks": deleted}


def list_documents() -> List[Dict]:
    return get_vector_store().list_documents()


def _rebuild_bm25(vector_store, bm25_retriever) -> None:
    """Sync BM25 index with the current Chroma corpus."""
    if vector_store.count == 0:
        return
    result = vector_store.collection.get(include=["documents", "metadatas"])
    bm25_retriever.build(result["documents"], result["metadatas"])
