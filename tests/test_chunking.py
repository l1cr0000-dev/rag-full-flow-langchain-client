from __future__ import annotations

import pytest

from app.core.models import Document
from app.services.chunking import chunk_documents, split_text


def test_split_text_keeps_overlap() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = split_text(text, chunk_size=10, overlap=3)

    assert chunks[0] == "abcdefghij"
    assert chunks[1].startswith("hij")
    assert "".join(chunk[:1] for chunk in chunks)


def test_split_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, overlap=10)


def test_chunk_documents_preserves_metadata() -> None:
    document = Document(
        doc_id="doc-1",
        title="Policy",
        source="policy.md",
        page="1",
        section="intro",
        text="# Scope\nThis is a production RAG policy. It includes retrieval and rerank.",
    )

    chunks = chunk_documents([document], chunk_size=40, overlap=5, run_id="run-1")

    assert chunks
    assert chunks[0].doc_id == "doc-1"
    assert chunks[0].source == "policy.md"
    assert chunks[0].section == "Scope"
    assert chunks[0].run_id == "run-1"

