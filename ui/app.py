"""
HybridRAG — Streamlit Web UI

Run:
  streamlit run ui/app.py
"""
import json
import os

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(
    page_title="HybridRAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom styles ────────────────────────────────────────────────────────────
st.markdown("""
<style>
.source-card {
    background: #f8f9fa;
    border-left: 3px solid #4a90e2;
    padding: 8px 12px;
    margin: 4px 0;
    border-radius: 0 4px 4px 0;
    font-size: 0.85em;
}
.score-badge {
    background: #e3f2fd;
    color: #1565c0;
    padding: 1px 6px;
    border-radius: 10px;
    font-size: 0.78em;
    margin-left: 6px;
}
</style>
""", unsafe_allow_html=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def api_get(path: str):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post(path: str, **kwargs):
    try:
        r = requests.post(f"{API_BASE}{path}", timeout=60, **kwargs)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_delete(path: str):
    try:
        r = requests.delete(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def stream_chat(query: str, history: list):
    """Call /chat/stream and yield tokens."""
    payload = {"query": query, "history": history}
    try:
        with requests.post(
            f"{API_BASE}/chat/stream",
            json=payload,
            stream=True,
            timeout=120,
        ) as resp:
            resp.raise_for_status()
            sources = []
            for line in resp.iter_lines():
                if not line:
                    continue
                line = line.decode("utf-8")
                if not line.startswith("data: "):
                    continue
                data = json.loads(line[6:])
                if data["type"] == "sources":
                    sources = data["sources"]
                elif data["type"] == "token":
                    yield data["content"], sources
                elif data["type"] == "done":
                    break
    except Exception as e:
        st.error(f"Stream error: {e}")


# ── sidebar — document management ────────────────────────────────────────────

with st.sidebar:
    st.title("🔍 HybridRAG")
    st.caption("BM25 + Vector + RRF · Cross-Encoder Reranker")

    st.divider()

    # Health check
    health = api_get("/health")
    if health:
        st.success(f"✓ Connected · {health.get('documents', 0)} docs · {health.get('chunks', 0)} chunks")
        st.caption(f"LLM: {health.get('llm_provider', '?')}")
    else:
        st.error("✗ API unreachable — make sure the server is running")

    st.divider()
    st.subheader("📂 Knowledge Base")

    # Upload file
    uploaded = st.file_uploader(
        "Upload document",
        type=["pdf", "txt", "md", "docx"],
        help="Supported: PDF, TXT, Markdown, DOCX",
    )
    if uploaded and st.button("➕ Ingest File"):
        with st.spinner("Ingesting..."):
            result = api_post(
                "/documents/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
            )
        if result:
            st.success(f"✓ {result['source']} — {result['chunk_count']} chunks")
            st.rerun()

    # Ingest URL
    url_input = st.text_input("Or paste a URL", placeholder="https://example.com/doc")
    if st.button("➕ Ingest URL") and url_input:
        with st.spinner("Fetching & ingesting..."):
            result = api_post("/documents/url", json={"url": url_input})
        if result:
            st.success(f"✓ {result['source']} — {result['chunk_count']} chunks")
            st.rerun()

    # Document list
    st.divider()
    docs = api_get("/documents") or []
    if docs:
        st.caption(f"{len(docs)} document(s) in knowledge base:")
        for doc in docs:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"📄 `{doc['source']}`")
            if col2.button("🗑", key=f"del_{doc['doc_id']}"):
                api_delete(f"/documents/{doc['doc_id']}")
                st.rerun()
    else:
        st.info("No documents yet. Upload one above.")

    st.divider()
    if st.button("🗑 Clear chat history"):
        st.session_state.messages = []
        st.rerun()


# ── main — chat interface ─────────────────────────────────────────────────────

st.header("💬 Chat with your documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 {len(msg['sources'])} source(s)", expanded=False):
                for s in msg["sources"]:
                    score = s.get("rerank_score") or s.get("rrf_score", 0)
                    st.markdown(
                        f'<div class="source-card">'
                        f'<strong>{s["source"]}</strong>'
                        f'<span class="score-badge">score {score:.3f}</span>'
                        f'<br><small>{s["text"][:200]}{"..." if len(s["text"]) > 200 else ""}</small>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build history for API
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    # Stream assistant response
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        final_sources = []

        for token, sources in stream_chat(prompt, history):
            full_answer += token
            placeholder.markdown(full_answer + "▌")
            if sources:
                final_sources = sources

        placeholder.markdown(full_answer)

        # Show sources
        if final_sources:
            with st.expander(f"📚 {len(final_sources)} source(s)", expanded=False):
                for s in final_sources:
                    score = s.get("rerank_score") or s.get("rrf_score", 0)
                    st.markdown(
                        f'<div class="source-card">'
                        f'<strong>{s["source"]}</strong>'
                        f'<span class="score-badge">score {score:.3f}</span>'
                        f'<br><small>{s["text"][:200]}{"..." if len(s["text"]) > 200 else ""}</small>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "sources": final_sources,
    })
