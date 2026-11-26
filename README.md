# Multilingual RAG Assistant (Arabic / French / English)

A Retrieval-Augmented Generation (RAG) system that answers questions about your own documents (PDF, TXT, Markdown). It retrieves the most relevant passages with a vector search and gives them to a local LLM, so answers are grounded in your documents and always show their sources.

**Author:** Madani Toufik Zine El Abidine — 5th-year Engineering student in Artificial Intelligence, Université de Saïda Dr. Moulay Tahar (2026–2027)

## Features
- Loads `.pdf`, `.txt` and `.md` files (PDF page numbers kept as metadata)
- Overlapping chunking that respects sentence boundaries
- Multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) — works for Arabic, French and English
- FAISS vector index saved to disk (no re-indexing on every run)
- Local, free LLM through [Ollama](https://ollama.com); automatic **retrieval-only fallback** if Ollama is not running
- Two interfaces: command line (`main.py`) and web UI (`app.py`, Streamlit)
- Unit tests with `pytest`

## Architecture
```
Documents -> Loader -> Chunker -> Embedder -> FAISS index
                                                  |
Question -> Embedder -> top-k search -------------+
                             |
                   Prompt (context + question) -> LLM (Ollama) -> Answer + sources
```
More details in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Installation
```bash
git clone https://github.com/toufikmadani/rag-assistant.git
cd rag-assistant
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### (Optional) Enable answer generation with Ollama
```bash
# install Ollama from https://ollama.com, then:
ollama pull llama3.2
```
Without Ollama the app still works and returns the most relevant passages.

## Usage
Put your documents in `data/documents/` (two samples are included), then:

```bash
python main.py ingest                      # build the index
python main.py ask "What is RAG?"          # single question
python main.py chat                        # interactive mode
streamlit run app.py                       # web interface
```

Example questions for the sample data:
- `What is RAG and why does it reduce hallucinations?`
- `Qu'est-ce que l'apprentissage automatique ?`

## Configuration
Copy `.env.example` and/or set environment variables: `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `OLLAMA_URL`, `OLLAMA_MODEL`.

## Project structure
```
.
├── app.py                 # Streamlit UI
├── main.py                # CLI
├── requirements.txt
├── data/documents/        # your source documents
├── docs/ARCHITECTURE.md
├── src/rag/
│   ├── config.py          # settings
│   ├── loader.py          # PDF/TXT/MD loading
│   ├── chunker.py         # overlapping chunks
│   ├── embedder.py        # sentence-transformers
│   ├── vector_store.py    # FAISS index + persistence
│   ├── llm.py             # Ollama client
│   └── pipeline.py        # full RAG pipeline
└── tests/
```

## Tests
```bash
pytest -q
```

## Limitations and future work
- Scanned PDFs need OCR (not included)
- Exact flat index: fine for thousands of chunks, use an approximate index for millions
- Possible improvements: re-ranking, hybrid BM25 + vector search, answer evaluation (RAGAS)

## License
MIT
