"""Sentence-Transformers wrapper (multilingual: Arabic, French, English...)."""
from typing import List

import numpy as np


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = self._load().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine similarity == inner product
            show_progress_bar=len(texts) > 50,
        )
        return vectors.astype("float32")
