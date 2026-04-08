# HybridRAG

**Production-grade RAG engine with Hybrid Retrieval and Cross-Encoder Reranking.**

Most RAG tutorials only implement naive vector search. HybridRAG combines **BM25 sparse retrieval + dense vector retrieval**, fuses them with **Reciprocal Rank Fusion (RRF)**, and optionally re-ranks with a **Cross-Encoder** — the same pipeline used in enterprise search systems.

---

## Architecture

```
                        ┌─────────────────────────────────────────────┐
                        │              Ingestion Pipeline              │
                        │                                              │
  PDF / TXT /  ─────►  │  load_document  ──►  split_text  ──►  embed │
  DOCX / URL            │                                     │        │
                        └─────────────────────────────────────┼────────┘
                                                              │
                                          ┌───────────────────┴──────────┐
                                          │                              │
                                    ChromaDB (dense)              BM25 index
                                     (persistent)                (in-memory)
                                          │                              │
                        ┌─────────────────┴──────────────────────────────┐
                        │               Retrieval Pipeline               │
                        │                                                │
  Query  ──────────────►│  embed_query                                   │
                        │      │                                         │
                        │      ├──► Vector search  (top N)  ──┐          │
                        │      └──► BM25 search    (top N)  ──┤          │
                        │                                     ▼          │
                        │                          RRF Fusion            │
                        │                   (Reciprocal Rank Fusion)     │
                        │                               │                │
                        │                               ▼                │
                        │                    Cross-Encoder Reranker      │
                        │                       (optional, BAAI)         │
                        │                               │                │
                        └───────────────────────────────┼────────────────┘
                                                        │
                                                   Top-K chunks
                                                        │
                                                        ▼
                                               LLM (DeepSeek / OpenAI
                                                  / Claude)  ──► Answer
```

---

## Why Hybrid Retrieval?

| Method | Strength | Weakness |
|--------|----------|----------|
| Dense vector only | Semantic similarity | Misses exact keywords |
| BM25 only | Exact keyword match | No semantic understanding |
| **Hybrid (RRF)** | **Both** | Slight latency overhead |

**RRF (Reciprocal Rank Fusion):** Each retriever contributes a ranked list. RRF score = `Σ 1/(k + rank)` where `k=60`. Combining ranks (not raw scores) avoids scale mismatch between cosine similarity and BM25 scores.

**Cross-Encoder Reranker:** A `(query, passage)` pair is scored jointly — far more accurate than bi-encoder similarity, but too slow for first-stage retrieval. Applied only to the small RRF candidate set.

---

## Features

- **Multi-format ingestion** — PDF, TXT, Markdown, DOCX, web URLs
- **Hybrid retrieval** — BM25 + Chroma vector search + RRF fusion
- **Cross-encoder reranking** — BAAI/bge-reranker (optional)
- **Streaming responses** — Server-Sent Events (SSE)
- **Multi-LLM support** — DeepSeek (default), OpenAI, Anthropic Claude
- **Persistent knowledge base** — ChromaDB survives restarts
- **Web UI** — Streamlit with document management + source highlighting
- **REST API** — FastAPI with auto-generated docs at `/docs`
- **Docker Compose** — one-command deployment
- **Test suite** — pytest for chunking, BM25, and RRF logic

---

## Quick Start

### Option 1 — Local (Python 3.10+)

```bash
# 1. Clone & install
git clone https://github.com/Famiglistimo-one/hybrid-rag.git
cd hybrid-rag
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env — set DEEPSEEK_API_KEY (or OPENAI_API_KEY)

# 3. Start API server
python -m app.main

# 4. Start Web UI (new terminal)
streamlit run ui/app.py
```

Open **http://localhost:8501** in your browser.

### Option 2 — Docker Compose

```bash
cp .env.example .env
# Edit .env

docker-compose up --build
```

- Web UI: http://localhost:8501
- API docs: http://localhost:8000/docs

---

## Configuration

Key settings in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `deepseek` | `deepseek` \| `openai` \| `anthropic` |
| `DEEPSEEK_API_KEY` | — | DeepSeek API key |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | Local embedding model (auto-downloaded) |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder model; set `""` to disable |
| `TOP_K_RETRIEVAL` | `20` | Candidates from hybrid search |
| `TOP_K_RERANK` | `5` | Final results after reranking |
| `BM25_WEIGHT` | `0.3` | BM25 share in RRF (0 = pure vector, 1 = pure BM25) |
| `CHUNK_SIZE` | `500` | Characters per chunk |

---

## API Reference

### Documents

```
POST   /documents/upload     Upload a file (multipart/form-data)
POST   /documents/url        Ingest from URL  {"url": "https://..."}
GET    /documents            List all documents
DELETE /documents/{doc_id}   Remove a document
```

### Chat

```
POST /chat         Full response  {"query": "...", "history": [...]}
POST /chat/stream  SSE streaming  (same body)
GET  /health       Service health check
```

#### Streaming example (curl)

```bash
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "What is RRF?", "history": []}' \
  --no-buffer
```

Response events:
```
data: {"type": "sources", "sources": [...]}
data: {"type": "token", "content": "RRF"}
data: {"type": "token", "content": " stands"}
...
data: {"type": "done"}
```

---

## Project Structure

```
hybrid-rag/
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── config.py                # Settings (pydantic-settings)
│   ├── api/
│   │   ├── chat.py              # Chat endpoints (sync + SSE stream)
│   │   └── documents.py         # Document CRUD
│   ├── core/
│   │   ├── ingestion.py         # Multi-format document loader
│   │   ├── chunking.py          # Smart text splitter with overlap
│   │   ├── embedder.py          # Dense embedder (sentence-transformers)
│   │   ├── bm25_retriever.py    # BM25 sparse retriever
│   │   ├── vector_store.py      # ChromaDB wrapper
│   │   ├── hybrid_retriever.py  # RRF fusion ← core of the project
│   │   ├── reranker.py          # Cross-encoder reranker
│   │   ├── generator.py         # LLM streaming generator
│   │   └── document_service.py  # Ingestion orchestration
│   └── models/
│       └── schemas.py           # Pydantic request/response models
├── ui/
│   └── app.py                   # Streamlit Web UI
├── tests/
│   ├── test_chunking.py
│   ├── test_bm25.py
│   └── test_hybrid.py
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Comparison: Naive RAG vs HybridRAG

| | Naive RAG | HybridRAG |
|--|-----------|-----------|
| Retrieval | Vector only | BM25 + Vector + RRF |
| Reranking | None | Cross-Encoder (BAAI) |
| Document formats | .txt | PDF, TXT, MD, DOCX, URL |
| Interface | CLI | Web UI + REST API |
| Deployment | Manual | Docker Compose |
| Persistence | In-memory | ChromaDB (disk) |
| LLM support | Single | DeepSeek / OpenAI / Claude |
| Streaming | No | SSE streaming |
| Tests | No | pytest suite |

---

## Tech Stack

- **FastAPI** — async REST API + SSE streaming
- **Streamlit** — Web UI
- **ChromaDB** — persistent vector store
- **sentence-transformers** — BAAI/bge embedding + cross-encoder reranker
- **rank-bm25** — BM25Okapi sparse retrieval
- **pypdf / python-docx / beautifulsoup4** — document ingestion
- **OpenAI SDK** — DeepSeek + OpenAI (OpenAI-compatible)
- **Anthropic SDK** — Claude
- **Docker Compose** — containerised deployment

---

## License

MIT
