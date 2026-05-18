from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.services.evaluation import evaluate_questions, load_eval_questions
from app.services.pipeline import ServiceContainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline RAG evaluation.")
    parser.add_argument("--file", required=True, help="JSONL evaluation file.")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--generate-answers", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    services = ServiceContainer(settings)
    eval_path = Path(args.file)
    if not eval_path.is_absolute():
        eval_path = settings.project_root / eval_path
    questions = load_eval_questions(eval_path)

    def retrieve_fn(query: str, top_k: int):
        return services.retriever.search(query, top_k=top_k)

    def answer_fn(query: str, trace):
        answer, _ = services.rag_flow.answer_from_trace(query, trace)
        return answer

    try:
        report = evaluate_questions(
            questions,
            retrieve_fn=retrieve_fn,
            answer_fn=answer_fn if args.generate_answers else None,
            top_k=args.top_k or settings.top_k,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        services.vector_store.close()


if __name__ == "__main__":
    main()
