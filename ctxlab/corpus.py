"""Loading documents and the labeled question set."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    section: str = ""


@dataclass(frozen=True)
class QAItem:
    qid: str
    question: str
    answer: str | None
    evidence: str | None
    doc_id: str | None
    qtype: str
    meta: dict = field(default_factory=dict)

    @property
    def answerable(self) -> bool:
        return self.evidence is not None


def load_documents(folder: str | Path) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).glob("*.md")) + sorted(Path(folder).glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        first = text.strip().splitlines()[0] if text.strip() else path.stem
        title = first.lstrip("#").strip() or path.stem
        docs.append(Document(doc_id=path.stem, title=title, text=text))
    if not docs:
        raise FileNotFoundError(f"No .md or .txt documents found in {folder}")
    return docs


def load_qa(path: str | Path) -> list[QAItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(
            QAItem(
                qid=row["id"],
                question=row["question"],
                answer=row.get("answer"),
                evidence=row.get("evidence"),
                doc_id=row.get("doc"),
                qtype=row.get("type", "factual"),
            )
        )
    return items
