from __future__ import annotations

import math
import re
from functools import cached_property

from app.core.models import RetrievalCandidate


TOKEN_RE = re.compile(r"[a-zA-Z0-9_./-]+|[\u4e00-\u9fff]")


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "auto"):
        self.model_name = model_name
        self.device = None if device == "auto" else device

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder

        if self.device:
            return CrossEncoder(self.model_name, device=self.device)
        return CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        top_n: int | None = None,
    ) -> list[RetrievalCandidate]:
        if not candidates:
            return []
        pairs = [(query, _candidate_text(candidate)) for candidate in candidates]
        scores = self.model.predict(pairs)
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
            candidate.score = float(score)
            candidate.metadata["reranker_model"] = self.model_name
        return _sort_and_rank(candidates, top_n)


class LexicalReranker:
    """Fast fallback and test reranker based on exact term coverage."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        top_n: int | None = None,
    ) -> list[RetrievalCandidate]:
        query_terms = set(_tokens(query))
        for candidate in candidates:
            text_terms = set(_tokens(_candidate_text(candidate)))
            overlap = len(query_terms & text_terms)
            coverage = overlap / max(len(query_terms), 1)
            candidate.rerank_score = coverage + candidate.score * 0.05
            candidate.score = candidate.rerank_score
            candidate.metadata["reranker_model"] = "lexical"
        return _sort_and_rank(candidates, top_n)


def mmr_select(
    candidates: list[RetrievalCandidate],
    top_k: int,
    lambda_mult: float = 0.72,
) -> list[RetrievalCandidate]:
    if len(candidates) <= top_k:
        for index, candidate in enumerate(candidates, start=1):
            candidate.selected_rank = index
        return candidates

    relevance = _minmax([candidate.rerank_score if candidate.rerank_score is not None else candidate.score for candidate in candidates])
    selected: list[int] = []
    remaining = set(range(len(candidates)))
    while remaining and len(selected) < top_k:
        best_index = None
        best_score = -math.inf
        for index in remaining:
            diversity_penalty = 0.0
            if selected:
                diversity_penalty = max(
                    _jaccard(_candidate_text(candidates[index]), _candidate_text(candidates[chosen]))
                    for chosen in selected
                )
            mmr_score = lambda_mult * relevance[index] - (1 - lambda_mult) * diversity_penalty
            if mmr_score > best_score:
                best_score = mmr_score
                best_index = index
        assert best_index is not None
        remaining.remove(best_index)
        selected.append(best_index)
        candidates[best_index].metadata["mmr_score"] = round(best_score, 6)

    output = [candidates[index] for index in selected]
    for index, candidate in enumerate(output, start=1):
        candidate.selected_rank = index
    return output


def _sort_and_rank(candidates: list[RetrievalCandidate], top_n: int | None) -> list[RetrievalCandidate]:
    sorted_candidates = sorted(candidates, key=lambda item: item.score, reverse=True)
    if top_n is not None:
        sorted_candidates = sorted_candidates[:top_n]
    for index, candidate in enumerate(sorted_candidates, start=1):
        candidate.rerank_rank = index
    return sorted_candidates


def _candidate_text(candidate: RetrievalCandidate) -> str:
    chunk = candidate.chunk
    return f"{chunk.title}\n{chunk.section}\n{chunk.text}"


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _jaccard(left: str, right: str) -> float:
    left_terms = set(_tokens(left))
    right_terms = set(_tokens(right))
    if not left_terms or not right_terms:
        return 0.0
    return len(left_terms & right_terms) / len(left_terms | right_terms)


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high == low:
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]
