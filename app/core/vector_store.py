"""
Chroma-based persistent vector store.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings

COLLECTION_NAME = "hybrid_rag"


@lru_cache(maxsize=1)
def get_vector_store() -> "VectorStore":
    return VectorStore()


class VectorStore:
    def __init__(self):
        cfg = get_settings()
        self.client = chromadb.PersistentClient(
            path=cfg.chroma_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"[VectorStore] collection='{COLLECTION_NAME}', docs={self.collection.count()}")

    # ── write ────────────────────────────────────────────────────────────────

    def add(
        self,
        doc_id: str,
        chunks: List[str],
        embeddings: List[List[float]],
        metadatas: List[dict],
    ) -> None:
        """Upsert chunks for a document (idempotent)."""
        ids = [f"{doc_id}#{i}" for i in range(len(chunks))]
        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def delete(self, doc_id: str) -> int:
        """Delete all chunks belonging to doc_id. Returns deleted count."""
        results = self.collection.get(where={"doc_id": {"$eq": doc_id}})
        ids = results["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    # ── read ─────────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: List[float],
        top_k: int,
    ) -> List[Tuple[str, dict, float]]:
        """
        Return top_k nearest chunks.

        Returns list of (text, metadata, distance).
        Distance is cosine distance [0, 2]; lower = more similar.
        """
        if self.collection.count() == 0:
            return []
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        items = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            items.append((text, meta, float(dist)))
        return items

    def list_documents(self) -> List[dict]:
        """Return deduplicated list of ingested documents."""
        if self.collection.count() == 0:
            return []
        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        seen, docs = set(), []
        for m in all_meta:
            doc_id = m.get("doc_id", "")
            if doc_id not in seen:
                seen.add(doc_id)
                docs.append({"doc_id": doc_id, "source": m.get("source", doc_id)})
        return docs

    @property
    def count(self) -> int:
        return self.collection.count()
