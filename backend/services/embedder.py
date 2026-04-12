"""
Embedding service using HuggingFace sentence-transformers.
Model: all-MiniLM-L6-v2 (384 dimensions, free, ~90MB download on first use)
"""
from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print("Loading embedding model all-MiniLM-L6-v2...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Model loaded.")
    return _model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts and return list of 384-dim vectors."""
    model = get_model()
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    model = get_model()
    embedding = model.encode([query], normalize_embeddings=True)
    return embedding[0].tolist()
