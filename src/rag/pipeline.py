"""End-to-end RAG pipeline: load -> chunk -> embed -> index -> retrieve -> generate."""
from pathlib import Path
from typing import Dict, List, Optional

from .chunker import chunk_text
from .config import Settings
from .embedder import Embedder
from .llm import OllamaLLM
from .loader import load_directory
from .vector_store import VectorStore

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say you don't know.
Answer in the same language as the question.

Context:
{context}

Question: {question}

Answer:"""


class RAGPipeline:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()
        self.embedder = Embedder(self.settings.embedding_model)
        self.llm = OllamaLLM(self.settings.ollama_url, self.settings.ollama_model)
        self.store: Optional[VectorStore] = None

    # ---------- indexing ----------
    def build_index(self, data_dir: Optional[Path] = None) -> int:
        docs = load_directory(data_dir or self.settings.data_dir)
        chunks: List[Dict] = []
        for doc in docs:
            for piece in chunk_text(doc.text, self.settings.chunk_size, self.settings.chunk_overlap):
                chunks.append({"text": piece, "source": doc.source, "page": doc.page})
        if not chunks:
            raise ValueError("No text found. Add .txt, .md or .pdf files to the data folder.")
        vectors = self.embedder.encode([c["text"] for c in chunks])
        self.store = VectorStore(vectors.shape[1])
        self.store.add(vectors, chunks)
        self.store.save(self.settings.index_dir)
        return len(chunks)

    def load_index(self) -> None:
        self.store = VectorStore.load(self.settings.index_dir)

    def ensure_index(self) -> None:
        if self.store is not None:
            return
        if (self.settings.index_dir / "faiss.index").exists():
            self.load_index()
        else:
            self.build_index()

    # ---------- querying ----------
    def retrieve(self, question: str, k: Optional[int] = None) -> List[Dict]:
        self.ensure_index()
        q_vec = self.embedder.encode([question])[0]
        results = self.store.search(q_vec, k or self.settings.top_k)
        return [{**chunk, "score": score} for chunk, score in results]

    def answer(self, question: str) -> Dict:
        hits = self.retrieve(question)
        if not hits:
            return {"answer": "No documents indexed.", "sources": [], "mode": "none"}
        context = "\n\n".join(f"[{i+1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
        if self.llm.is_available():
            text = self.llm.generate(PROMPT_TEMPLATE.format(context=context, question=question))
            mode = f"ollama:{self.settings.ollama_model}"
        else:
            text = ("(LLM not available - showing the most relevant passages instead. "
                    "Start Ollama for generated answers.)\n\n" + context)
            mode = "retrieval-only"
        return {"answer": text, "sources": hits, "mode": mode}
