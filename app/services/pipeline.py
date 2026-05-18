from __future__ import annotations

from functools import cached_property

from app.core.config import Settings
from app.services.conversation import ConversationStore
from app.services.embeddings import LocalEmbeddingModel
from app.services.generation import LocalQwenGenerator
from app.services.indexing import IndexingService
from app.services.rag_flow import LangChainRAGFlow
from app.services.retrieval import RetrievalService, build_default_reranker
from app.services.vector_store import WeaviateVectorStore


class ServiceContainer:
    def __init__(self, settings: Settings):
        self.settings = settings

    @cached_property
    def embeddings(self) -> LocalEmbeddingModel:
        return LocalEmbeddingModel(self.settings.embedding_model_name, device=self.settings.device)

    @cached_property
    def vector_store(self) -> WeaviateVectorStore:
        return WeaviateVectorStore(self.settings)

    @cached_property
    def reranker(self):
        return build_default_reranker(self.settings)

    @cached_property
    def retriever(self) -> RetrievalService:
        return RetrievalService(self.settings, self.embeddings, self.vector_store, self.reranker)

    @cached_property
    def indexer(self) -> IndexingService:
        return IndexingService(self.settings, self.embeddings, self.vector_store)

    @cached_property
    def generator(self) -> LocalQwenGenerator:
        return LocalQwenGenerator(self.settings)

    @cached_property
    def rag_flow(self) -> LangChainRAGFlow:
        return LangChainRAGFlow(self.settings, self.retriever, self.generator)

    @cached_property
    def conversations(self) -> ConversationStore:
        return ConversationStore()
