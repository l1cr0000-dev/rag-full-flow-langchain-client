from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    source: str
    text: str
    page: str = ""
    section: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str
    page: str = ""
    section: str = ""
    run_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_properties(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "section": self.section,
            "run_id": self.run_id,
        }


@dataclass
class RetrievalCandidate:
    chunk: Chunk
    score: float = 0.0
    retrieval_mode: str = "vector"
    vector_distance: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None
    coarse_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    selected_rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        data = {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "source": self.chunk.source,
            "page": self.chunk.page,
            "section": self.chunk.section,
            "score": self.score,
            "retrieval_mode": self.retrieval_mode,
            "vector_distance": self.vector_distance,
            "bm25_score": self.bm25_score,
            "vector_rank": self.vector_rank,
            "keyword_rank": self.keyword_rank,
            "coarse_rank": self.coarse_rank,
            "rerank_score": self.rerank_score,
            "rerank_rank": self.rerank_rank,
            "selected_rank": self.selected_rank,
            "metadata": self.metadata,
        }
        if include_text:
            data["text"] = self.chunk.text
        return data


@dataclass(frozen=True)
class Citation:
    index: int
    doc_id: str
    title: str
    source: str
    page: str
    chunk_id: str
    score: float | None = None
    text_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "doc_id": self.doc_id,
            "title": self.title,
            "source": self.source,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "score": self.score,
            "text_preview": self.text_preview,
        }


@dataclass(frozen=True)
class ChatTurn:
    role: str
    content: str
    citations: list[Citation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "citations": [citation.to_dict() for citation in self.citations],
        }


@dataclass(frozen=True)
class RetrievalTrace:
    coarse_candidates: list[RetrievalCandidate]
    reranked_candidates: list[RetrievalCandidate]
    selected: list[RetrievalCandidate]

    def to_dict(self) -> dict[str, Any]:
        return {
            "coarse_candidates": [item.to_dict() for item in self.coarse_candidates],
            "reranked_candidates": [item.to_dict() for item in self.reranked_candidates],
            "selected": [item.to_dict() for item in self.selected],
        }

