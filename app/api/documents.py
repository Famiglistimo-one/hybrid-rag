"""
Document management API.
  POST /documents/upload   — upload a file
  POST /documents/url      — ingest from URL
  GET  /documents          — list all documents
  DELETE /documents/{id}   — remove a document
"""
from __future__ import annotations

import os
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core import document_service
from app.models.schemas import (
    DeleteResponse, DocumentInfo, IngestResponse, IngestURLRequest,
)

router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


@router.post("/upload", response_model=IngestResponse)
async def upload_file(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1].lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = document_service.ingest(tmp_path)
        result["source"] = file.filename  # use original name
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(tmp_path)

    return result


@router.post("/url", response_model=IngestResponse)
async def ingest_url(body: IngestURLRequest):
    try:
        result = document_service.ingest(body.url)
    except Exception as e:
        raise HTTPException(422, str(e))
    return result


@router.get("", response_model=list[DocumentInfo])
async def list_documents():
    return document_service.list_documents()


@router.delete("/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: str):
    result = document_service.delete(doc_id)
    if result["deleted_chunks"] == 0:
        raise HTTPException(404, f"Document '{doc_id}' not found")
    return result
