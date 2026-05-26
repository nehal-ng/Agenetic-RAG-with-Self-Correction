from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache

import numpy as np
from langchain_core.embeddings import Embeddings
from shared.environment import load_environment

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "what", "when", "which", "with",
}

DEFAULT_SENTENCE_TRANSFORMER = "all-MiniLM-L6-v2"
load_environment()


def tokenize(text: str) -> list[str]:
    raw = re.findall(r"[A-Za-z0-9_]+", text.lower())
    normalized = []
    for token in raw:
        if token in STOPWORDS:
            continue
        if token.endswith("s") and len(token) > 4:
            token = token[:-1]
        normalized.append(token)
    return normalized


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) or 1.0
    return float(np.dot(vec_a, vec_b) / denom)


class HeuristicEmbedder:
    dim = 256

    def embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=float)
        for token in tokenize(text):
            slot = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16) % self.dim
            vector[slot] += 1.0
        norm = np.linalg.norm(vector) or 1.0
        return (vector / norm).tolist()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


def get_embedding_model_name() -> str:
    return os.getenv("LOCAL_EMBEDDING_MODEL", DEFAULT_SENTENCE_TRANSFORMER)


@lru_cache(maxsize=4)
def _load_sentence_transformer(model_name: str):
    if os.getenv("AGENTIC_RAG_USE_HEURISTICS", "true").lower() == "true":
        return None
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)
    except Exception:
        return None


def get_sentence_transformer():
    return _load_sentence_transformer(get_embedding_model_name())


def embed_text(text: str) -> list[float]:
    model = get_sentence_transformer()
    if model is None:
        return HeuristicEmbedder().embed(text)
    return model.encode(text, normalize_embeddings=True).tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_sentence_transformer()
    if model is None:
        return HeuristicEmbedder().embed_many(texts)
    return model.encode(texts, normalize_embeddings=True).tolist()


class LocalEmbeddingAdapter(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        return embed_text(text)
