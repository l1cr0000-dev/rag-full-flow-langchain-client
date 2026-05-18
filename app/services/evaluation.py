from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from app.core.models import RetrievalTrace


RetrieveFn = Callable[[str, int], RetrievalTrace]
AnswerFn = Callable[[str, RetrievalTrace], str]


def load_eval_questions(path: str | Path) -> list[dict]:
    questions: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                questions.append(json.loads(line))
    return questions


def evaluate_questions(
    questions: list[dict],
    retrieve_fn: RetrieveFn,
    answer_fn: AnswerFn | None = None,
    top_k: int = 5,
) -> dict:
    rows: list[dict] = []
    for item in questions:
        query = item["query"]
        relevant_doc_ids = set(item.get("relevant_doc_ids", []))
        trace = retrieve_fn(query, top_k)
        selected_doc_ids = [candidate.doc_id for candidate in trace.selected]
        coarse_doc_ids = [candidate.doc_id for candidate in trace.coarse_candidates[:top_k]]
        answer = answer_fn(query, trace) if answer_fn else ""
        citations = _extract_citations(answer)
        row = {
            "query": query,
            "relevant_doc_ids": sorted(relevant_doc_ids),
            "retrieved_doc_ids": selected_doc_ids,
            "coarse_doc_ids": coarse_doc_ids,
            "hit": _hit(selected_doc_ids, relevant_doc_ids),
            "pre_rerank_hit": _hit(coarse_doc_ids, relevant_doc_ids),
            "precision_at_k": _precision(selected_doc_ids, relevant_doc_ids, top_k),
            "recall_at_k": _recall(selected_doc_ids, relevant_doc_ids),
            "mrr": _mrr(selected_doc_ids, relevant_doc_ids),
            "pre_rerank_mrr": _mrr(coarse_doc_ids, relevant_doc_ids),
            "citation_coverage": None,
            "context_support": None,
            "hallucination_rate_estimate": None,
            "quality_score": None,
            "answer": answer,
        }
        if answer_fn:
            row["citation_coverage"] = _citation_coverage(citations, len(trace.selected))
            row["context_support"] = _context_support(answer, [candidate.chunk.text for candidate in trace.selected])
            row["hallucination_rate_estimate"] = _hallucination_estimate(row)
            row["quality_score"] = _quality_score(row)
        rows.append(row)

    count = max(len(rows), 1)
    return {
        "count": len(rows),
        "hit_rate": sum(row["hit"] for row in rows) / count,
        "pre_rerank_hit_rate": sum(row["pre_rerank_hit"] for row in rows) / count,
        "precision_at_k": sum(row["precision_at_k"] for row in rows) / count,
        "recall_at_k": sum(row["recall_at_k"] for row in rows) / count,
        "mrr": sum(row["mrr"] for row in rows) / count,
        "pre_rerank_mrr": sum(row["pre_rerank_mrr"] for row in rows) / count,
        "citation_coverage": _average_optional(rows, "citation_coverage"),
        "context_support": _average_optional(rows, "context_support"),
        "hallucination_rate_estimate": _average_optional(rows, "hallucination_rate_estimate"),
        "answer_quality": _average_optional(rows, "quality_score"),
        "rows": rows,
    }


def _hit(doc_ids: list[str], relevant_doc_ids: set[str]) -> bool:
    if not relevant_doc_ids:
        return not doc_ids
    return bool(set(doc_ids) & relevant_doc_ids)


def _precision(doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    top = doc_ids[:k]
    if not top:
        return 0.0
    if not relevant_doc_ids:
        return 1.0 if not top else 0.0
    return sum(doc_id in relevant_doc_ids for doc_id in top) / len(top)


def _recall(doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    if not relevant_doc_ids:
        return 1.0 if not doc_ids else 0.0
    return sum(doc_id in relevant_doc_ids for doc_id in doc_ids) / len(relevant_doc_ids)


def _mrr(doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    if not relevant_doc_ids:
        return 0.0
    for index, doc_id in enumerate(doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / index
    return 0.0


def _extract_citations(answer: str) -> set[int]:
    return {int(value) for value in re.findall(r"\[(\d+)\]", answer or "")}


def _citation_coverage(citations: set[int], selected_count: int) -> float:
    if selected_count == 0:
        return 1.0 if not citations else 0.0
    return min(len(citations), selected_count) / selected_count


def _context_support(answer: str, contexts: list[str]) -> float:
    if not answer:
        return 0.0
    if "根据当前知识库无法确认" in answer:
        return 1.0
    context = "".join(contexts)
    sentences = [part.strip() for part in re.split(r"[。！？!?;\n]+", answer) if len(part.strip()) >= 8]
    if not sentences:
        return 0.0
    supported = 0
    for sentence in sentences:
        terms = [term for term in re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z0-9_./-]+", sentence) if len(term) >= 2]
        if terms and sum(term in context for term in terms) / len(terms) >= 0.35:
            supported += 1
    return supported / len(sentences)


def _hallucination_estimate(row: dict) -> float:
    if "根据当前知识库无法确认" in row.get("answer", ""):
        return 0.0
    unsupported = 1.0 - row["context_support"]
    missing_citation = 1.0 - row["citation_coverage"]
    return max(0.0, min(1.0, unsupported * 0.65 + missing_citation * 0.35))


def _quality_score(row: dict) -> float:
    return round(
        row["hit"] * 0.35
        + row["context_support"] * 0.35
        + row["citation_coverage"] * 0.2
        + max(0.0, 1.0 - row["hallucination_rate_estimate"]) * 0.1,
        4,
    )


def _average_optional(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return sum(values) / len(values)
