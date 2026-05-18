from __future__ import annotations

import uuid
from pathlib import Path
from typing import Protocol

from app.core.config import Settings
from app.services.chunking import chunk_documents
from app.services.loaders import load_documents


class EmbeddingBatchClient(Protocol):
    def embed_many(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        ...


class ChunkVectorStore(Protocol):
    def insert_chunks(self, chunks, vectors: list[list[float]]) -> int:
        ...


class IndexingService:
    def __init__(self, settings: Settings, embeddings: EmbeddingBatchClient, vector_store: ChunkVectorStore):
        self.settings = settings
        self.embeddings = embeddings
        self.vector_store = vector_store

    def index_paths(self, paths: list[str | Path]) -> dict:
        run_id = str(uuid.uuid4())
        documents = load_documents(paths)
        chunks = chunk_documents(
            documents,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
            run_id=run_id,
        )
        vectors = self.embeddings.embed_many([chunk.text for chunk in chunks])
        inserted = self.vector_store.insert_chunks(chunks, vectors)
        return {
            "run_id": run_id,
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "inserted_count": inserted,
            "doc_ids": sorted({document.doc_id for document in documents}),
        }

