from __future__ import annotations

import hashlib
import re
from dataclasses import replace

from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.models import Chunk, Document


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
TEXT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", ". ", "; ", " ", ""]


def split_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    text = text.strip()
    if not text:
        return []
    splitter = build_text_splitter(chunk_size=chunk_size, overlap=overlap)
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 700,
    overlap: int = 120,
    run_id: str = "",
) -> list[Chunk]:
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}
    splitter = build_text_splitter(chunk_size=chunk_size, overlap=overlap)
    for document in documents:
        for section_doc in _split_by_headings(document):
            langchain_doc = to_langchain_document(section_doc)
            for split_doc in splitter.split_documents([langchain_doc]):
                text = split_doc.page_content.strip()
                if not text:
                    continue
                metadata = split_doc.metadata
                counters[document.doc_id] = counters.get(document.doc_id, 0) + 1
                index = counters[document.doc_id]
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}-chunk-{index:04d}",
                        doc_id=str(metadata.get("doc_id", document.doc_id)),
                        title=str(metadata.get("title", document.title)),
                        source=str(metadata.get("source", document.source)),
                        page=str(metadata.get("page", document.page)),
                        section=str(metadata.get("section", section_doc.section)),
                        text=text,
                        run_id=run_id,
                        metadata=document.metadata,
                    )
                )
    return chunks


def build_text_splitter(chunk_size: int = 700, overlap: int = 120) -> RecursiveCharacterTextSplitter:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=TEXT_SEPARATORS,
        keep_separator=True,
    )


def to_langchain_document(document: Document) -> LangChainDocument:
    metadata = {
        **document.metadata,
        "doc_id": document.doc_id,
        "title": document.title,
        "source": document.source,
        "page": document.page,
        "section": document.section,
    }
    return LangChainDocument(page_content=document.text, metadata=metadata)


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _split_by_headings(document: Document) -> list[Document]:
    lines = document.text.splitlines()
    sections: list[Document] = []
    current_title = document.section
    current_lines: list[str] = []

    def flush() -> None:
        if not current_lines:
            return
        text = "\n".join(current_lines).strip()
        if text:
            sections.append(replace(document, section=current_title, text=text))

    for line in lines:
        match = HEADING_RE.match(line.strip())
        if match:
            flush()
            current_title = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)
    flush()

    if not sections:
        return [document]
    return sections
