from __future__ import annotations

import re
from typing import Protocol

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda

from app.core.models import ChatTurn, Citation, RetrievalCandidate


SYSTEM_PROMPT = """You are a production RAG assistant.
Answer in Chinese.
Use only the supplied evidence blocks as factual grounding.
If the evidence is insufficient, say "根据当前知识库无法确认".
Cite every important claim with evidence numbers like [1].
Do not cite conversation history as evidence."""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """Recent conversation, for intent only:
{history}

Evidence:
{context}

Current question:
{question}

Write a concise answer with source citations. If the answer is absent from Evidence, refuse with the required phrase.""",
        ),
    ]
)


class MessageGenerator(Protocol):
    def generate(self, messages) -> str:
        ...


def build_context(candidates: list[RetrievalCandidate], max_chars: int) -> tuple[str, list[Citation]]:
    blocks: list[str] = []
    citations: list[Citation] = []
    total = 0
    for index, candidate in enumerate(candidates, start=1):
        chunk = candidate.chunk
        block = (
            f"[{index}] title: {chunk.title}\n"
            f"source: {chunk.source} page: {chunk.page or '-'} chunk: {chunk.chunk_id}\n"
            f"rerank_score: {candidate.rerank_score if candidate.rerank_score is not None else candidate.score:.4f}\n"
            f"content: {chunk.text}"
        )
        if blocks and total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)
        citations.append(
            Citation(
                index=index,
                doc_id=chunk.doc_id,
                title=chunk.title,
                source=chunk.source,
                page=chunk.page,
                chunk_id=chunk.chunk_id,
                score=candidate.rerank_score if candidate.rerank_score is not None else candidate.score,
                text_preview=chunk.text[:220],
            )
        )
    return "\n\n".join(blocks), citations


def build_messages(
    question: str,
    candidates: list[RetrievalCandidate],
    history: list[ChatTurn],
    max_context_chars: int,
) -> tuple[list[dict[str, str]], list[Citation]]:
    prompt_inputs, citations = build_prompt_inputs(
        question=question,
        candidates=candidates,
        history=history,
        max_context_chars=max_context_chars,
    )
    messages = RAG_PROMPT.format_messages(**prompt_inputs)
    return [_message_to_dict(message) for message in messages], citations


def build_prompt_inputs(
    question: str,
    candidates: list[RetrievalCandidate],
    history: list[ChatTurn],
    max_context_chars: int,
) -> tuple[dict[str, str], list[Citation]]:
    context, citations = build_context(candidates, max_chars=max_context_chars)
    history_text = _format_history(history)
    return {
        "history": history_text or "(none)",
        "context": context or "(no evidence retrieved)",
        "question": question,
    }, citations


def build_langchain_answer_chain(generator: MessageGenerator) -> Runnable[dict[str, str], str]:
    llm = RunnableLambda(lambda prompt_value: generator.generate(prompt_value.to_messages()))
    return RAG_PROMPT | llm | StrOutputParser()


def generate_answer_with_langchain(
    generator: MessageGenerator,
    question: str,
    candidates: list[RetrievalCandidate],
    history: list[ChatTurn],
    max_context_chars: int,
) -> tuple[str, list[Citation]]:
    prompt_inputs, citations = build_prompt_inputs(
        question=question,
        candidates=candidates,
        history=history,
        max_context_chars=max_context_chars,
    )
    answer = build_langchain_answer_chain(generator).invoke(prompt_inputs)
    return ensure_answer_citations(answer, citations), citations


def ensure_answer_citations(answer: str, citations: list[Citation]) -> str:
    if not citations or re.search(r"\[\d+\]", answer):
        return answer
    lines = ["", "引用来源："]
    for citation in citations:
        page = f"，page={citation.page}" if citation.page else ""
        lines.append(f"[{citation.index}] {citation.title}，{citation.source}{page}，chunk={citation.chunk_id}")
    return answer.rstrip() + "\n".join(lines)


def _format_history(history: list[ChatTurn]) -> str:
    lines: list[str] = []
    for turn in history:
        role = "user" if turn.role == "user" else "assistant"
        content = turn.content.strip().replace("\n", " ")
        lines.append(f"{role}: {content[:500]}")
    return "\n".join(lines)


def _message_to_dict(message: BaseMessage) -> dict[str, str]:
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }
    role = role_map.get(message.type, "user")
    return {"role": role, "content": str(message.content)}
