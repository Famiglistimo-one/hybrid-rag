from pydantic import BaseModel, Field
from typing import List, Optional


class IngestURLRequest(BaseModel):
    url: str = Field(..., description="HTTP/HTTPS URL to ingest")


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    chunk_count: int


class DeleteResponse(BaseModel):
    doc_id: str
    deleted_chunks: int


class DocumentInfo(BaseModel):
    doc_id: str
    source: str


class ChatMessage(BaseModel):
    role: str   # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatMessage] = Field(default_factory=list)
    top_k: Optional[int] = None


class SourceChunk(BaseModel):
    text: str
    source: str
    doc_id: str
    rrf_score: float
    rerank_score: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
