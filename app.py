"""Streamlit web interface:  streamlit run app.py"""
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from src.rag import RAGPipeline

st.set_page_config(page_title="RAG Assistant", page_icon="📚")
st.title("📚 Multilingual RAG Assistant")


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


rag = get_pipeline()

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload .pdf / .txt / .md", type=["pdf", "txt", "md"],
                               accept_multiple_files=True)
    if st.button("Build index") and uploads:
        folder = Path(tempfile.mkdtemp())
        for f in uploads:
            (folder / f.name).write_bytes(f.getvalue())
        with st.spinner("Indexing..."):
            n = rag.build_index(folder)
        shutil.rmtree(folder, ignore_errors=True)
        st.success(f"Indexed {n} chunks")
    if st.button("Re-index data/documents"):
        with st.spinner("Indexing..."):
            n = rag.build_index()
        st.success(f"Indexed {n} chunks")
    st.caption(f"LLM: {'Ollama ✅' if rag.llm.is_available() else 'not running (retrieval-only)'}")

question = st.text_input("Ask a question about your documents")
if question:
    with st.spinner("Thinking..."):
        result = rag.answer(question)
    st.subheader("Answer")
    st.write(result["answer"])
    st.subheader("Sources")
    for h in result["sources"]:
        page = f" - p.{h['page']}" if h.get("page") else ""
        with st.expander(f"{h['source']}{page}  (score {h['score']:.3f})"):
            st.write(h["text"])
