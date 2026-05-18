from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from langchain_core.runnables import RunnableLambda

from app.core.config import Settings
from app.core.models import ChatTurn, Citation, RetrievalTrace
from app.services.prompts import (
    build_langchain_answer_chain,
    build_prompt_inputs,
    ensure_answer_citations,
)


class Retriever(Protocol):
    def search(
        self,
        query: str,
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> RetrievalTrace:
        ...


class Generator(Protocol):
    def generate(self, messages) -> str:
        ...


@dataclass(frozen=True)
class RAGFlowResult:
    answer: str
    citations: list[Citation]
    trace: RetrievalTrace


class LangChainRAGFlow:
    """LCEL orchestration for retrieve -> prompt -> local LLM answer."""

    def __init__(self, settings: Settings, retriever: Retriever, generator: Generator):
        self.settings = settings
        self.retriever = retriever
        self.answer_chain = build_langchain_answer_chain(generator)
        self.chain = RunnableLambda(self._retrieve) | RunnableLambda(self._answer)

    def answer(
        self,
        question: str,
        history: list[ChatTurn] | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> RAGFlowResult:
        return self.chain.invoke(
            {
                "question": question,
                "history": history or [],
                "top_k": top_k,
                "candidate_k": candidate_k,
            }
        )

    def answer_from_trace(
        self,
        question: str,
        trace: RetrievalTrace,
        history: list[ChatTurn] | None = None,
    ) -> tuple[str, list[Citation]]:
        prompt_inputs, citations = build_prompt_inputs(
            question=question,
            candidates=trace.selected,
            history=history or [],
            max_context_chars=self.settings.max_context_chars,
        )
        answer = self.answer_chain.invoke(prompt_inputs)
        return ensure_answer_citations(answer, citations), citations

    def _retrieve(self, payload: dict) -> dict:
        trace = self.retriever.search(
            payload["question"],
            top_k=payload.get("top_k"),
            candidate_k=payload.get("candidate_k"),
        )
        return {**payload, "trace": trace}

    def _answer(self, payload: dict) -> RAGFlowResult:
        answer, citations = self.answer_from_trace(
            question=payload["question"],
            trace=payload["trace"],
            history=payload.get("history") or [],
        )
        return RAGFlowResult(answer=answer, citations=citations, trace=payload["trace"])
