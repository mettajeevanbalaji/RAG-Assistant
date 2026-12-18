"""Streamlit app: Hybrid RAG assistant for the Invest Telangana Global Summit 2026 report.

Run:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from rag.config import load_settings
from rag.errors import RagError, describe_error
from rag.service import RagService

st.set_page_config(page_title="Invest Telangana 2026 Assistant", page_icon="📊", layout="wide")

EXAMPLES = [
    "How much investment was pledged at the summit?",
    "Where and when was the summit held?",
    "What are CURE, PURE and RARE?",
    "Which sectors attracted the most investment?",
]


def get_settings():
    try:
        return load_settings(), None
    except RagError as exc:
        return None, describe_error(exc)


def get_service(settings, rebuild: bool = False):
    """Keep one RagService per browser session; rebuild only when asked or when the key changes."""
    fingerprint = hash(settings.api_key.get_secret_value()) if settings.api_key else None
    cached = st.session_state.get("service")
    if cached and not rebuild and st.session_state.get("fingerprint") == fingerprint:
        return cached
    service = RagService.from_settings(settings, rebuild=rebuild)
    st.session_state["service"], st.session_state["fingerprint"] = service, fingerprint
    return service


def show_sources(docs):
    with st.expander(f"Sources ({len(docs)} chunks)"):
        for i, d in enumerate(docs, 1):
            m = d.metadata
            st.markdown(
                f"**[{i}] page {m.get('page')}**  ·  fused score {m.get('rrf_score')}  ·  "
                f"vector rank {m.get('dense_rank') or '-'}  ·  keyword rank {m.get('bm25_rank') or '-'}"
            )
            st.caption(d.page_content)


def main() -> None:
    st.title("📊 Invest Telangana Global Summit 2026 Assistant")
    st.caption("Ask questions about the summit report. Answers come only from the report, with sources shown.")

    settings, config_error = get_settings()
    if config_error:
        st.error(config_error)
        st.stop()

    with st.sidebar:
        st.header("Settings")
        if settings.api_key is None:
            typed = st.text_input("Gemini API key", type="password",
                                  help="Kept in memory for this session only. Never written to disk.")
            if typed:
                settings = settings.with_api_key(typed)
        else:
            st.success("API key loaded from environment")
        top_k = st.slider("Chunks to retrieve", 1, 8, settings.top_k)
        dense_weight = st.slider("Vector weight (0 = keyword only, 1 = vector only)", 0.0, 1.0, 0.5, 0.1)
        retrieve_only = st.checkbox("Show matching chunks only (no Gemini answer)", value=False)
        rebuild = st.button("Rebuild index")

    if settings.api_key is None:
        st.info("Enter your Gemini API key in the sidebar to start.")
        st.stop()

    try:
        with st.spinner("Preparing the search index (first run embeds the report)..."):
            service = get_service(settings, rebuild)
    except Exception as exc:  # noqa: BLE001 - shown as a safe message
        st.error(describe_error(exc, settings.api_key.get_secret_value()))
        st.stop()
    if rebuild:
        st.sidebar.success("Index rebuilt")

    history = st.session_state.setdefault("history", [])
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("docs"):
                show_sources(msg["docs"])

    cols = st.columns(len(EXAMPLES))
    picked = next((q for c, q in zip(cols, EXAMPLES) if c.button(q, use_container_width=True)), None)
    question = st.chat_input("Ask about the summit...") or picked
    if not question:
        return

    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            docs = service.retrieve(question, top_k, dense_weight)
            if docs and docs[0].metadata.get("retrieval_mode") == "keyword_only":
                st.warning("Vector search was unavailable, so this used keyword search only.")
            if retrieve_only:
                reply = f"Showing the {len(docs)} best matching chunks."
                st.markdown(reply)
            else:
                reply = st.write_stream(service.stream_answer(question, docs))
            show_sources(docs)
            history.append({"role": "assistant", "content": reply, "docs": docs})
        except RagError as exc:
            st.error(describe_error(exc, settings.api_key.get_secret_value()))
        except Exception as exc:  # noqa: BLE001
            st.error(describe_error(exc, settings.api_key.get_secret_value()))


main()
