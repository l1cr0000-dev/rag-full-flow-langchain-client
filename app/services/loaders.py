from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

from app.core.models import Document


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}
FRONT_MATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


class DocumentLoadError(RuntimeError):
    pass


def load_documents(paths: Iterable[str | Path]) -> list[Document]:
    documents: list[Document] = []
    for path in paths:
        documents.extend(load_document(path))
    return documents


def load_document(path: str | Path) -> list[Document]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentLoadError(f"Unsupported file type {suffix!r}; supported: {supported}")
    if not file_path.exists():
        raise DocumentLoadError(f"Document not found: {file_path}")

    if suffix in {".txt", ".md"}:
        return [_load_text_document(file_path)]
    if suffix == ".pdf":
        return _load_pdf_document(file_path)
    if suffix == ".docx":
        return [_load_docx_document(file_path)]
    raise DocumentLoadError(f"Unsupported file type: {suffix}")


def _load_text_document(path: Path) -> Document:
    text = path.read_text(encoding="utf-8")
    metadata, body = _parse_front_matter(text)
    title = metadata.get("title") or _title_from_markdown(body) or path.stem
    return Document(
        doc_id=metadata.get("doc_id") or _stable_doc_id(path),
        title=title,
        source=metadata.get("source") or path.name,
        section=metadata.get("section", ""),
        page=metadata.get("page", ""),
        text=_normalize_text(body),
        metadata=metadata,
    )


def _load_pdf_document(path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency behavior
        raise DocumentLoadError("Install pypdf to parse PDF files.") from exc

    reader = PdfReader(str(path))
    documents: list[Document] = []
    base_doc_id = _stable_doc_id(path)
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = _normalize_text(text)
        if not text:
            continue
        documents.append(
            Document(
                doc_id=base_doc_id,
                title=path.stem,
                source=path.name,
                page=str(page_index),
                text=text,
                metadata={"parser": "pypdf"},
            )
        )
    if not documents:
        raise DocumentLoadError(f"No extractable text found in PDF: {path.name}")
    return documents


def _load_docx_document(path: Path) -> Document:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:  # pragma: no cover - dependency behavior
        raise DocumentLoadError("Install python-docx to parse DOCX files.") from exc

    docx = DocxDocument(str(path))
    paragraphs = [paragraph.text.strip() for paragraph in docx.paragraphs if paragraph.text.strip()]
    text = _normalize_text("\n\n".join(paragraphs))
    if not text:
        raise DocumentLoadError(f"No extractable text found in DOCX: {path.name}")
    return Document(
        doc_id=_stable_doc_id(path),
        title=path.stem,
        source=path.name,
        text=text,
        metadata={"parser": "python-docx"},
    )


def _parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text

    metadata: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip()
    return metadata, match.group(2).strip()


def _title_from_markdown(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return None


def _stable_doc_id(path: Path) -> str:
    payload = f"{path.name}:{path.stat().st_size}:{path.stat().st_mtime_ns}".encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()[:12]
    return f"{path.stem}-{digest}"


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

