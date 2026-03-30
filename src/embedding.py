"""Embedding utilities for semantic retrieval."""

from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Load and return a sentence-transformer model."""
    return SentenceTransformer(model_name)


def embed_texts(texts: List[str], model: SentenceTransformer) -> np.ndarray:
    """
    Convert a list of texts into dense vectors.

    We request NumPy output so it can be passed directly into FAISS.
    """
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return embeddings.astype("float32")


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    L2-normalize vectors so inner product behaves like cosine similarity.
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return embeddings / norms
