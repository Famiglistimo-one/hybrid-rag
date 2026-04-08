"""
Chat API.
  POST /chat          — non-streaming, returns full answer + sources
  POST /chat/stream   — SSE streaming response
"""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.core.hybrid_retriever import retrieve
from app.core.reranker import get_reranker
from app.core.generator import stream_answer
from app.core.vector_store import get_vector_store
from app.models.schemas import ChatRequest, ChatResponse, SourceChunk

router = APIRouter(prefix="/chat", tags=["chat"])


def _get_chunks(request: ChatRequest):
    if get_vector_store().count == 0:
        raise HTTPException(400, "Knowledge base is empty. Please upload documents first.")

    candidates = retrieve(request.query, top_k=None)
    if not candidates:
        raise HTTPException(404, "No relevant documents found.")

    cfg_top_k = request.top_k
    reranker = get_reranker()
    from app.config import get_settings
    final_k = cfg_top_k or get_settings().top_k_rerank
    chunks = reranker.rerank(request.query, candidates, top_k=final_k)
    return chunks


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):
    chunks = _get_chunks(request)
    history = [m.model_dump() for m in request.history]

    # Collect full streaming response
    answer_parts = []
    for token in stream_answer(request.query, chunks, history):
        answer_parts.append(token)
    answer = "".join(answer_parts)

    sources = [SourceChunk(**{k: v for k, v in c.items() if k in SourceChunk.model_fields}) for c in chunks]
    return ChatResponse(answer=answer, sources=sources)


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """Server-Sent Events streaming endpoint."""
    chunks = _get_chunks(request)
    history = [m.model_dump() for m in request.history]
    sources = [
        {k: v for k, v in c.items() if k in SourceChunk.model_fields}
        for c in chunks
    ]

    def generate():
        # First event: sources metadata
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        # Stream answer tokens
        for token in stream_answer(request.query, chunks, history):
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
