from __future__ import annotations

from functools import cached_property

from langchain_core.embeddings import Embeddings


class LocalEmbeddingModel(Embeddings):
    def __init__(self, model_name: str, device: str = "auto"):
        self.model_name = model_name
        self.device = None if device == "auto" else device

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        if self.device:
            return SentenceTransformer(self.model_name, device=self.device)
        return SentenceTransformer(self.model_name)

    def embed(self, text: str) -> list[float]:
        return self.embed_query(text)

    def embed_many(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return self._embed_batch(texts, batch_size=batch_size)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text], batch_size=1)[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    def _embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()


class HashEmbeddingModel(Embeddings):
    """Small deterministic embedding implementation used by tests."""

    def __init__(self, dimensions: int = 16):
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        return self.embed_query(text)

    def embed_many(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [_hash_vector(text, self.dimensions) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return _hash_vector(text, self.dimensions)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_many(texts)


def _hash_vector(text: str, dimensions: int) -> list[float]:
    values = [0.0] * dimensions
    for index, char in enumerate(text):
        bucket = (ord(char) + index) % dimensions
        values[bucket] += 1.0
    norm = sum(value * value for value in values) ** 0.5 or 1.0
    return [value / norm for value in values]
