from __future__ import annotations

from app.core.config import Settings
from app.core.models import Chunk, RetrievalCandidate, RetrievalTrace
from app.services.generation import EvidenceOnlyGenerator
from app.services.rag_flow import LangChainRAGFlow


class StaticRetriever:
    def __init__(self, trace: RetrievalTrace):
        self.trace = trace

    def search(self, query: str, top_k: int | None = None, candidate_k: int | None = None) -> RetrievalTrace:
        return self.trace


def test_langchain_rag_flow_returns_trace_and_answer() -> None:
    candidate = RetrievalCandidate(
        chunk=Chunk(
            chunk_id="doc-1-chunk-0001",
            doc_id="doc-1",
            title="Guide",
            source="guide.md",
            text="LangChain flow keeps retrieval evidence available.",
        ),
        rerank_score=0.9,
        selected_rank=1,
    )
    trace = RetrievalTrace(coarse_candidates=[candidate], reranked_candidates=[candidate], selected=[candidate])

    flow = LangChainRAGFlow(Settings.from_env(), StaticRetriever(trace), EvidenceOnlyGenerator())
    result = flow.answer("How does the RAG flow work?", top_k=1, candidate_k=2)

    assert result.trace is trace
    assert "[1]" in result.answer
    assert result.citations[0].source == "guide.md"
