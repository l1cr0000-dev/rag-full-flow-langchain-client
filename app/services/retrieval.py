from __future__ import annotations

from typing import Protocol

from app.core.config import Settings
from app.core.models import RetrievalCandidate, RetrievalTrace
from app.services.reranking import CrossEncoderReranker, LexicalReranker, mmr_select


class EmbeddingClient(Protocol):
    def embed(self, text: str) -> list[float]:
        ...


class VectorStore(Protocol):
    def vector_search(self, query_vector: list[float], limit: int) -> list[RetrievalCandidate]:
        ...

    def keyword_search(self, query: str, limit: int) -> list[RetrievalCandidate]:
        ...


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        top_n: int | None = None,
    ) -> list[RetrievalCandidate]:
        ...


class RetrievalService:
    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingClient,
        vector_store: VectorStore,
        reranker: Reranker | None = None,
    ):
        self.settings = settings
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.reranker = reranker or LexicalReranker()

    def search(
        self,
        query: str,
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> RetrievalTrace:
        top_k = top_k or self.settings.top_k
        candidate_k = candidate_k or self.settings.candidate_k
        query_vector = self.embeddings.embed(query)

        vector_results = self.vector_store.vector_search(query_vector, candidate_k)
        keyword_results = self.vector_store.keyword_search(query, candidate_k)
        coarse = merge_candidates(vector_results, keyword_results)
        coarse = coarse[:candidate_k]

        reranked = self.reranker.rerank(query, [clone_candidate(item) for item in coarse], top_n=candidate_k)
        selected = mmr_select(reranked, top_k=top_k, lambda_mult=self.settings.mmr_lambda)
        return RetrievalTrace(coarse_candidates=coarse, reranked_candidates=reranked, selected=selected)


def build_default_reranker(settings: Settings) -> CrossEncoderReranker:
    return CrossEncoderReranker(settings.reranker_model_name, device=settings.device)


def merge_candidates(
    vector_results: list[RetrievalCandidate],
    keyword_results: list[RetrievalCandidate],
) -> list[RetrievalCandidate]:
    merged: dict[str, RetrievalCandidate] = {}

    for item in vector_results:
        fused = 1.0 / (60 + (item.vector_rank or 999))
        item.metadata["rrf_score"] = item.metadata.get("rrf_score", 0.0) + fused
        item.score = fused
        merged[item.chunk_id] = item

    for item in keyword_results:
        fused = 1.0 / (60 + (item.keyword_rank or 999))
        existing = merged.get(item.chunk_id)
        if existing:
            existing.retrieval_mode = "hybrid"
            existing.keyword_rank = item.keyword_rank
            existing.bm25_score = item.bm25_score
            existing.metadata["rrf_score"] = existing.metadata.get("rrf_score", 0.0) + fused
            existing.score = existing.metadata["rrf_score"]
        else:
            item.metadata["rrf_score"] = fused
            item.score = fused
            merged[item.chunk_id] = item

    sorted_items = sorted(merged.values(), key=lambda candidate: candidate.score, reverse=True)
    for index, item in enumerate(sorted_items, start=1):
        item.coarse_rank = index
    return sorted_items


def clone_candidate(candidate: RetrievalCandidate) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk=candidate.chunk,
        score=candidate.score,
        retrieval_mode=candidate.retrieval_mode,
        vector_distance=candidate.vector_distance,
        bm25_score=candidate.bm25_score,
        vector_rank=candidate.vector_rank,
        keyword_rank=candidate.keyword_rank,
        coarse_rank=candidate.coarse_rank,
        rerank_score=candidate.rerank_score,
        rerank_rank=candidate.rerank_rank,
        selected_rank=candidate.selected_rank,
        metadata=dict(candidate.metadata),
    )

