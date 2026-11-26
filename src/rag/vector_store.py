"""FAISS-backed vector store with JSON metadata persistence."""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: List[Dict] = []

    def add(self, embeddings: np.ndarray, chunks: List[Dict]) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks must have the same length")
        self.index.add(np.ascontiguousarray(embeddings, dtype="float32"))
        self.chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, k: int = 4) -> List[Tuple[Dict, float]]:
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype="float32")
        scores, ids = self.index.search(q, k)
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "faiss.index"))
        (directory / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        directory = Path(directory)
        index = faiss.read_index(str(directory / "faiss.index"))
        store = cls(index.d)
        store.index = index
        store.chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        return store
