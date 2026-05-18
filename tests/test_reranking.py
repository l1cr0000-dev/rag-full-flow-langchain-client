from __future__ import annotations

from app.core.models import Chunk, RetrievalCandidate
from app.services.reranking import LexicalReranker, mmr_select
from app.services.retrieval import merge_candidates


def candidate(chunk_id: str, doc_id: str, text: str, score: float = 0.1) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk=Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            title=doc_id,
            source=f"{doc_id}.md",
            text=text,
        ),
        score=score,
    )


def test_lexical_reranker_moves_relevant_chunk_first() -> None:
    items = [
        candidate("c1", "doc-a", "unrelated deployment notes"),
        candidate("c2", "doc-b", "vector retrieval rerank improves RAG context"),
    ]

    reranked = LexicalReranker().rerank("RAG retrieval rerank", items)

    assert reranked[0].chunk_id == "c2"
    assert reranked[0].rerank_rank == 1


def test_merge_candidates_combines_vector_and_keyword_hits() -> None:
    vector = candidate("c1", "doc-a", "vector hit")
    vector.vector_rank = 1
    keyword = candidate("c1", "doc-a", "keyword hit")
    keyword.keyword_rank = 1
    keyword.bm25_score = 2.0

    merged = merge_candidates([vector], [keyword])

    assert len(merged) == 1
    assert merged[0].retrieval_mode == "hybrid"
    assert merged[0].keyword_rank == 1


def test_mmr_select_prefers_diverse_context() -> None:
    items = [
        candidate("c1", "doc-a", "rerank rerank rerank", score=0.9),
        candidate("c2", "doc-a", "rerank rerank rerank again", score=0.85),
        candidate("c3", "doc-b", "evaluation hallucination citation", score=0.8),
    ]
    for item in items:
        item.rerank_score = item.score

    selected = mmr_select(items, top_k=2, lambda_mult=0.55)

    assert len(selected) == 2
    assert selected[0].selected_rank == 1

