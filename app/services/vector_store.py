from __future__ import annotations

import math
import os
from typing import Any

from app.core.config import Settings
from app.core.models import Chunk, RetrievalCandidate


RETURN_PROPERTIES = ["chunk_id", "doc_id", "title", "text", "source", "page", "section", "run_id"]


class VectorStoreError(RuntimeError):
    pass


class WeaviateVectorStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None

    @property
    def client(self):
        if self._client is None:
            os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
            os.environ["no_proxy"] = "localhost,127.0.0.1,::1"
            import weaviate

            self._client = weaviate.connect_to_local(
                host=self.settings.weaviate_host,
                port=self.settings.weaviate_http_port,
                grpc_port=self.settings.weaviate_grpc_port,
            )
        return self._client

    @property
    def collection(self):
        self.ensure_collection()
        return self.client.collections.get(self.settings.collection_name)

    def healthcheck(self) -> tuple[bool, str]:
        try:
            return bool(self.client.is_ready()), "Weaviate is ready"
        except Exception as exc:  # pragma: no cover - depends on local service
            return False, str(exc)

    def ensure_collection(self) -> None:
        from weaviate.classes.config import Configure, DataType, Property

        if self.client.collections.exists(self.settings.collection_name):
            return
        self.client.collections.create(
            name=self.settings.collection_name,
            vector_config=Configure.Vectors.self_provided(),
            properties=[
                Property(name="chunk_id", data_type=DataType.TEXT),
                Property(name="doc_id", data_type=DataType.TEXT),
                Property(name="title", data_type=DataType.TEXT),
                Property(name="text", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT),
                Property(name="page", data_type=DataType.TEXT),
                Property(name="section", data_type=DataType.TEXT),
                Property(name="run_id", data_type=DataType.TEXT),
            ],
        )

    def insert_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        if len(chunks) != len(vectors):
            raise VectorStoreError("chunks and vectors length mismatch")
        from weaviate.classes.data import DataObject

        objects = [
            DataObject(properties=chunk.to_properties(), vector=vector)
            for chunk, vector in zip(chunks, vectors)
        ]
        if not objects:
            return 0
        response = self.collection.data.insert_many(objects)
        failures = getattr(response, "errors", None)
        if failures:
            raise VectorStoreError(f"Weaviate insert failed: {failures}")
        return len(objects)

    def vector_search(self, query_vector: list[float], limit: int) -> list[RetrievalCandidate]:
        from weaviate.classes.query import MetadataQuery

        response = self.collection.query.near_vector(
            near_vector=query_vector,
            target_vector="default",
            limit=limit,
            return_properties=RETURN_PROPERTIES,
            return_metadata=MetadataQuery(distance=True),
        )
        results: list[RetrievalCandidate] = []
        for rank, obj in enumerate(response.objects, start=1):
            distance = float(getattr(obj.metadata, "distance", 0.0) or 0.0)
            results.append(
                RetrievalCandidate(
                    chunk=chunk_from_properties(obj.properties),
                    score=1.0 - distance,
                    retrieval_mode="vector",
                    vector_distance=distance,
                    vector_rank=rank,
                )
            )
        if results:
            return results
        return self._manual_vector_search(query_vector, limit)

    def keyword_search(self, query: str, limit: int) -> list[RetrievalCandidate]:
        from weaviate.classes.query import MetadataQuery

        response = self.collection.query.bm25(
            query=query,
            query_properties=["title", "section", "text", "doc_id", "source"],
            limit=limit,
            return_properties=RETURN_PROPERTIES,
            return_metadata=MetadataQuery(score=True),
        )
        results: list[RetrievalCandidate] = []
        for rank, obj in enumerate(response.objects, start=1):
            bm25_score = float(getattr(obj.metadata, "score", 0.0) or 0.0)
            results.append(
                RetrievalCandidate(
                    chunk=chunk_from_properties(obj.properties),
                    score=bm25_score,
                    retrieval_mode="keyword",
                    bm25_score=bm25_score,
                    keyword_rank=rank,
                )
            )
        return results

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _manual_vector_search(self, query_vector: list[float], limit: int) -> list[RetrievalCandidate]:
        import requests

        session = requests.Session()
        session.trust_env = False
        response = session.get(
            f"http://{self.settings.weaviate_host}:{self.settings.weaviate_http_port}/v1/objects",
            params={
                "class": self.settings.collection_name,
                "limit": 10000,
                "include": "vector",
            },
            timeout=30,
        )
        response.raise_for_status()
        scored: list[tuple[float, dict[str, Any]]] = []
        for obj in response.json().get("objects", []):
            vector = obj.get("vectors", {}).get("default")
            if not vector:
                continue
            distance = 1.0 - _cosine(query_vector, vector)
            scored.append((distance, obj))

        scored.sort(key=lambda item: item[0])
        results: list[RetrievalCandidate] = []
        for rank, (distance, obj) in enumerate(scored[:limit], start=1):
            candidate = RetrievalCandidate(
                chunk=chunk_from_properties(obj.get("properties", {})),
                score=1.0 - distance,
                retrieval_mode="vector",
                vector_distance=distance,
                vector_rank=rank,
                metadata={"vector_search_fallback": "manual_cosine"},
            )
            results.append(candidate)
        return results


def chunk_from_properties(properties: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=str(properties.get("chunk_id", "")),
        doc_id=str(properties.get("doc_id", "")),
        title=str(properties.get("title", "")),
        text=str(properties.get("text", "")),
        source=str(properties.get("source", "")),
        page=str(properties.get("page", "")),
        section=str(properties.get("section", "")),
        run_id=str(properties.get("run_id", "")),
    )


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)
