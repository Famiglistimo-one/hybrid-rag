"""
LLM answer generator with streaming support.
Supports DeepSeek, OpenAI (and any OpenAI-compatible endpoint), Anthropic Claude.
"""
from __future__ import annotations

from typing import List, Dict, Iterator

from app.config import get_settings

SYSTEM_PROMPT = """你是一个专业的知识库问答助手。
请严格根据提供的参考资料来回答用户问题。
- 如果参考资料中有明确答案，请直接引用并回答。
- 如果参考资料不足以回答问题，请明确说明"根据现有资料无法回答此问题"。
- 回答要简洁、准确、有条理。
- 引用资料时可以用【来源：文件名】标注。"""


def build_context(chunks: List[Dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        source = c.get("source", "未知来源")
        parts.append(f"[参考资料{i}] 来源：{source}\n{c['text']}")
    return "\n\n".join(parts)


def build_messages(
    query: str,
    chunks: List[Dict],
    history: List[Dict],
) -> List[Dict]:
    context = build_context(chunks)
    user_content = f"参考资料：\n{context}\n\n问题：{query}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-10:])   # keep last 10 turns
    messages.append({"role": "user", "content": user_content})
    return messages


# ── streaming generators ─────────────────────────────────────────────────────

def stream_answer(
    query: str,
    chunks: List[Dict],
    history: List[Dict] | None = None,
) -> Iterator[str]:
    """Yield answer tokens as they are generated."""
    cfg = get_settings()
    messages = build_messages(query, chunks, history or [])

    if cfg.llm_provider == "anthropic":
        yield from _stream_anthropic(messages, cfg)
    else:
        yield from _stream_openai_compat(messages, cfg)


def _stream_openai_compat(messages: List[Dict], cfg) -> Iterator[str]:
    from openai import OpenAI

    if cfg.llm_provider == "deepseek":
        client = OpenAI(
            api_key=cfg.deepseek_api_key,
            base_url="https://api.deepseek.com/v1",
        )
        model = cfg.deepseek_model
    else:
        client = OpenAI(api_key=cfg.openai_api_key)
        model = cfg.openai_model

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        temperature=0.3,
        max_tokens=2048,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _stream_anthropic(messages: List[Dict], cfg) -> Iterator[str]:
    import anthropic

    client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user_msgs = [m for m in messages if m["role"] != "system"]

    with client.messages.stream(
        model=cfg.anthropic_model,
        system=system,
        messages=user_msgs,
        max_tokens=2048,
        temperature=0.3,
    ) as s:
        for text in s.text_stream:
            yield text
