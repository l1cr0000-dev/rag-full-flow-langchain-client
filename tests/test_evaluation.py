from __future__ import annotations

from app.core.models import Chunk, RetrievalCandidate, RetrievalTrace
from app.services.evaluation import evaluate_questions


def make_candidate(doc_id: str) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk=Chunk(
            chunk_id=f"{doc_id}-chunk-1",
            doc_id=doc_id,
            title=doc_id,
            source=f"{doc_id}.md",
            text="RAG rerank evidence.",
        ),
        score=1.0,
    )


def test_evaluate_questions_reports_rerank_metrics() -> None:
    questions = [{"query": "rerank", "relevant_doc_ids": ["doc-good"]}]

    def retrieve_fn(query: str, top_k: int) -> RetrievalTrace:
        coarse = [make_candidate("doc-bad"), make_candidate("doc-good")]
        selected = [make_candidate("doc-good")]
        return RetrievalTrace(coarse_candidates=coarse, reranked_candidates=selected, selected=selected)

    def answer_fn(query: str, trace: RetrievalTrace) -> str:
        return "Rerank 可以提升上下文排序 [1]。"

    report = evaluate_questions(questions, retrieve_fn, answer_fn=answer_fn, top_k=1)

    assert report["hit_rate"] == 1.0
    assert report["pre_rerank_hit_rate"] == 0.0
    assert report["mrr"] == 1.0
    assert report["rows"][0]["quality_score"] > 0

