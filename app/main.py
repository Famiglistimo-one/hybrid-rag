"""
HybridRAG — FastAPI application entry point.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, documents
from app.config import get_settings
from app.core.embedder import get_embedder
from app.core.reranker import get_reranker
from app.core.vector_store import get_vector_store
from app.core.bm25_retriever import get_bm25_retriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load heavy models at startup so the first request is fast."""
    cfg = get_settings()
    print(f"[Startup] LLM provider: {cfg.llm_provider}")
    get_embedder()      # loads sentence-transformer
    get_vector_store()  # opens Chroma
    get_reranker()      # loads cross-encoder (optional)

    # Rebuild BM25 from existing Chroma data (survives restarts)
    vs = get_vector_store()
    if vs.count > 0:
        result = vs.collection.get(include=["documents", "metadatas"])
        get_bm25_retriever().build(result["documents"], result["metadatas"])
        print(f"[Startup] BM25 rebuilt — {vs.count} chunks")

    yield
    print("[Shutdown] Bye.")


app = FastAPI(
    title="HybridRAG",
    description="Production-grade RAG with Hybrid Retrieval (BM25 + Vector + RRF) and Cross-Encoder Reranking",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/health")
def health():
    vs = get_vector_store()
    return {
        "status": "ok",
        "chunks": vs.count,
        "documents": len(vs.list_documents()),
        "llm_provider": get_settings().llm_provider,
    }


if __name__ == "__main__":
    import uvicorn
    cfg = get_settings()
    uvicorn.run("app.main:app", host=cfg.api_host, port=cfg.api_port, reload=True)
