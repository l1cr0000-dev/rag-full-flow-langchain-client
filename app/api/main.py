from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.services.evaluation import evaluate_questions, load_eval_questions
from app.services.pipeline import ServiceContainer


app = FastAPI(title="RAG Full Flow LangChain Client", version="0.1.0")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = None
    candidate_k: int | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = None
    top_k: int | None = None
    candidate_k: int | None = None


class EvaluationRunRequest(BaseModel):
    eval_file: str | None = None
    questions: list[dict] | None = None
    top_k: int | None = None
    generate_answers: bool = True


@lru_cache(maxsize=1)
def settings() -> Settings:
    return get_settings()


@lru_cache(maxsize=1)
def services() -> ServiceContainer:
    return ServiceContainer(settings())


@app.get("/health")
def health() -> dict:
    ok, message = services().vector_store.healthcheck()
    return {
        "api": "ok",
        "weaviate": {"ok": ok, "message": message},
        "models": {
            "embedding": settings().embedding_model_name,
            "reranker": settings().reranker_model_name,
            "llm": settings().llm_model_name,
            "load_policy": "lazy",
        },
        "collection": settings().collection_name,
    }


@app.post("/api/documents/index")
async def index_documents(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    upload_dir = settings().upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    try:
        for upload in files:
            filename = _safe_filename(upload.filename or "document")
            path = upload_dir / filename
            suffix = path.suffix
            stem = path.stem
            counter = 1
            while path.exists():
                path = upload_dir / f"{stem}-{counter}{suffix}"
                counter += 1
            path.write_bytes(await upload.read())
            saved_paths.append(path)
        return services().indexer.index_paths(saved_paths)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/retrieval/search")
def search(request: SearchRequest) -> dict:
    try:
        trace = services().retriever.search(
            request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
        )
        return trace.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    try:
        session_id = services().conversations.ensure_session(request.session_id)
        history = services().conversations.history(session_id, settings().history_turns)
        result = services().rag_flow.answer(
            request.question,
            history=history,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
        )
        trace = result.trace
        answer = result.answer
        citations = result.citations
        services().conversations.append_user(session_id, request.question)
        services().conversations.append_assistant(session_id, answer, citations)
        return {
            "session_id": session_id,
            "answer": answer,
            "citations": [citation.to_dict() for citation in citations],
            "retrieved_chunks": [candidate.to_dict() for candidate in trace.selected],
            "reranked_candidates": [candidate.to_dict() for candidate in trace.reranked_candidates],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/evaluations/run")
def run_evaluation(request: EvaluationRunRequest) -> dict:
    try:
        questions = request.questions
        if questions is None:
            if not request.eval_file:
                raise HTTPException(status_code=400, detail="eval_file or questions is required")
            questions = load_eval_questions(_resolve_eval_path(request.eval_file))

        def retrieve_fn(query: str, top_k: int):
            return services().retriever.search(query, top_k=top_k)

        def answer_fn(query: str, trace):
            answer, _ = services().rag_flow.answer_from_trace(query, trace)
            return answer

        return evaluate_questions(
            questions=questions,
            retrieve_fn=retrieve_fn,
            answer_fn=answer_fn if request.generate_answers else None,
            top_k=request.top_k or settings().top_k,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _safe_filename(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^a-zA-Z0-9._\-\u4e00-\u9fff]+", "_", name)
    return name or "document.txt"


def _resolve_eval_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return settings().project_root / path


def main() -> None:
    import uvicorn

    uvicorn.run(
        "app.api.main:app",
        host=settings().api_host,
        port=settings().api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
