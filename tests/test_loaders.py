from __future__ import annotations

from app.services.loaders import load_document


def test_load_markdown_front_matter(tmp_path) -> None:
    path = tmp_path / "guide.md"
    path.write_text(
        """---
doc_id: guide-1
title: RAG Guide
source: guide.md
section: overview
---
# Heading

Body text.
""",
        encoding="utf-8",
    )

    docs = load_document(path)

    assert len(docs) == 1
    assert docs[0].doc_id == "guide-1"
    assert docs[0].title == "RAG Guide"
    assert docs[0].section == "overview"
    assert "Body text" in docs[0].text

