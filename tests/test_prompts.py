from __future__ import annotations

from app.core.models import Chunk, RetrievalCandidate
from app.services.generation import EvidenceOnlyGenerator
from app.services.prompts import build_context, build_messages, generate_answer_with_langchain


def test_build_context_returns_citations() -> None:
    item = RetrievalCandidate(
        chunk=Chunk(
            chunk_id="doc-1-chunk-0001",
            doc_id="doc-1",
            title="Guide",
            source="guide.md",
            page="3",
            text="RAG answers must cite retrieved evidence.",
        ),
        rerank_score=0.8,
    )

    context, citations = build_context([item], max_chars=1000)

    assert "[1]" in context
    assert citations[0].source == "guide.md"
    assert citations[0].page == "3"


def test_build_messages_treats_history_as_intent_only() -> None:
    item = RetrievalCandidate(
        chunk=Chunk(
            chunk_id="c1",
            doc_id="doc-1",
            title="Guide",
            source="guide.md",
            text="Evidence text.",
        ),
        rerank_score=0.8,
    )

    messages, citations = build_messages("question", [item], [], max_context_chars=1000)

    assert "Recent conversation, for intent only" in messages[-1]["content"]
    assert citations


def test_langchain_answer_chain_returns_citations() -> None:
    item = RetrievalCandidate(
        chunk=Chunk(
            chunk_id="c1",
            doc_id="doc-1",
            title="Guide",
            source="guide.md",
            text="Evidence text.",
        ),
        rerank_score=0.8,
    )

    answer, citations = generate_answer_with_langchain(
        generator=EvidenceOnlyGenerator(),
        question="question",
        candidates=[item],
        history=[],
        max_context_chars=1000,
    )

    assert "[1]" in answer
    assert citations[0].chunk_id == "c1"
