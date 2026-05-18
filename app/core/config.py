from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


@dataclass(frozen=True)
class Settings:
    project_root: Path
    api_host: str
    api_port: int
    api_base_url: str
    weaviate_host: str
    weaviate_http_port: int
    weaviate_grpc_port: int
    collection_name: str
    embedding_model_name: str
    reranker_model_name: str
    llm_model_name: str
    device: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    candidate_k: int
    max_context_chars: int
    history_turns: int
    generation_max_new_tokens: int
    mmr_lambda: float
    upload_dir: Path
    eval_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        project_root = Path(__file__).resolve().parents[2]
        env_path = project_root / ".env"
        if load_dotenv and env_path.exists():
            load_dotenv(env_path)

        api_host = os.getenv("API_HOST", "127.0.0.1")
        api_port = _int_env("API_PORT", 8000)
        api_base_url = os.getenv("API_BASE_URL", f"http://{api_host}:{api_port}")

        upload_dir = project_root / os.getenv("RAG_UPLOAD_DIR", "data/uploads")
        eval_dir = project_root / os.getenv("RAG_EVAL_DIR", "data/eval")

        return cls(
            project_root=project_root,
            api_host=api_host,
            api_port=api_port,
            api_base_url=api_base_url,
            weaviate_host=os.getenv("WEAVIATE_HOST", "localhost"),
            weaviate_http_port=_int_env("WEAVIATE_HTTP_PORT", 8080),
            weaviate_grpc_port=_int_env("WEAVIATE_GRPC_PORT", 50051),
            collection_name=os.getenv("WEAVIATE_COLLECTION", "RagFullFlowLangChainChunk"),
            embedding_model_name=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
            reranker_model_name=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
            llm_model_name=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
            device=os.getenv("RAG_DEVICE", "auto"),
            chunk_size=_int_env("CHUNK_SIZE", 700),
            chunk_overlap=_int_env("CHUNK_OVERLAP", 120),
            top_k=_int_env("TOP_K", 5),
            candidate_k=_int_env("CANDIDATE_K", 20),
            max_context_chars=_int_env("MAX_CONTEXT_CHARS", 4500),
            history_turns=_int_env("HISTORY_TURNS", 4),
            generation_max_new_tokens=_int_env("GENERATION_MAX_NEW_TOKENS", 512),
            mmr_lambda=_float_env("MMR_LAMBDA", 0.72),
            upload_dir=upload_dir,
            eval_dir=eval_dir,
        )


def get_settings() -> Settings:
    return Settings.from_env()
