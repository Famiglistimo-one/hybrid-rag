"""
Document ingestion — supports PDF, TXT, Markdown, DOCX, and web URLs.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup


def load_document(source: str) -> str:
    """
    Load raw text from a file path or URL.

    Args:
        source: local file path or http(s) URL

    Returns:
        Extracted plain text
    """
    if source.startswith("http://") or source.startswith("https://"):
        return _load_url(source)

    suffix = Path(source).suffix.lower()
    loaders = {
        ".pdf":  _load_pdf,
        ".txt":  _load_txt,
        ".md":   _load_txt,
        ".docx": _load_docx,
    }
    loader = loaders.get(suffix)
    if loader is None:
        raise ValueError(f"Unsupported file type: {suffix}")
    return loader(source)


# ── private loaders ──────────────────────────────────────────────────────────

def _load_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _load_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _load_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _load_url(url: str, timeout: int = 15) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HybridRAG/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove noisy tags
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    # Collapse blank lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text
