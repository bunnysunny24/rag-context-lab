"""Chunking strategies.

Each chunker turns a Document into a list of Chunks. They differ in where they cut:
- FixedSizeChunker: every N words, with overlap (the common default).
- SentenceChunker: groups of whole sentences, so no sentence is ever split.
- HeadingChunker: one chunk per markdown section, falling back to sentence groups
  when a section is too long.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import Chunk, Document
from .text import split_sentences

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


class Chunker:
    name = "base"

    def chunk(self, doc: Document) -> list[Chunk]:  # pragma: no cover - interface
        raise NotImplementedError

    def chunk_all(self, docs: list[Document]) -> list[Chunk]:
        return [c for d in docs for c in self.chunk(d)]


@dataclass
class FixedSizeChunker(Chunker):
    size: int = 100
    overlap: int = 20

    def __post_init__(self):
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be >= 0 and smaller than size")
        self.name = f"fixed-{self.size}w-overlap{self.overlap}"

    def chunk(self, doc: Document) -> list[Chunk]:
        words = doc.text.split()
        step = self.size - self.overlap
        chunks = []
        for i, start in enumerate(range(0, max(len(words) - self.overlap, 1), step)):
            piece = " ".join(words[start : start + self.size])
            chunks.append(Chunk(f"{doc.doc_id}#f{i}", doc.doc_id, piece))
        return chunks


@dataclass
class SentenceChunker(Chunker):
    max_sentences: int = 4
    overlap_sentences: int = 1

    def __post_init__(self):
        if not 0 <= self.overlap_sentences < self.max_sentences:
            raise ValueError("overlap_sentences must be smaller than max_sentences")
        self.name = f"sentence-{self.max_sentences}-overlap{self.overlap_sentences}"

    def _group(self, doc_id: str, sentences: list[str], prefix: str, section: str) -> list[Chunk]:
        step = self.max_sentences - self.overlap_sentences
        out = []
        for i, start in enumerate(range(0, max(len(sentences) - self.overlap_sentences, 1), step)):
            text = " ".join(sentences[start : start + self.max_sentences])
            if text:
                out.append(Chunk(f"{doc_id}#{prefix}{i}", doc_id, text, section))
        return out

    def chunk(self, doc: Document) -> list[Chunk]:
        return self._group(doc.doc_id, split_sentences(doc.text), "s", "")


@dataclass
class HeadingChunker(Chunker):
    """One chunk per markdown section; each chunk is prefixed with its document and
    section titles so that short sections still carry their context."""

    max_words: int = 180
    include_titles: bool = True

    def __post_init__(self):
        self.name = f"heading-max{self.max_words}w"

    def chunk(self, doc: Document) -> list[Chunk]:
        matches = list(_HEADING_RE.finditer(doc.text))
        sections: list[tuple[str, str]] = []
        if not matches:
            sections.append(("", doc.text))
        else:
            if matches[0].start() > 0:
                sections.append(("", doc.text[: matches[0].start()]))
            for m, nxt in zip(matches, matches[1:] + [None]):
                body = doc.text[m.end() : nxt.start() if nxt else len(doc.text)]
                sections.append((m.group(2).strip(), body))

        chunks: list[Chunk] = []
        fallback = SentenceChunker(max_sentences=4, overlap_sentences=1)
        for si, (heading, body) in enumerate(sections):
            body = body.strip()
            if not body:
                continue
            prefix = ""
            if self.include_titles:
                prefix = doc.title if heading in ("", doc.title) else f"{doc.title} - {heading}"
                prefix += ": "
            if len(body.split()) <= self.max_words:
                text = "\n".join(" ".join(line.split()) for line in body.splitlines() if line.strip())
                chunks.append(Chunk(f"{doc.doc_id}#h{si}", doc.doc_id, prefix + text, heading))
            else:
                for c in fallback._group(doc.doc_id, split_sentences(body), f"h{si}.", heading):
                    chunks.append(Chunk(c.chunk_id, c.doc_id, prefix + c.text, heading))
        return chunks


def make_chunker(spec: dict) -> Chunker:
    kind = spec["type"]
    params = {k: v for k, v in spec.items() if k != "type"}
    if kind == "fixed":
        return FixedSizeChunker(**params)
    if kind == "sentence":
        return SentenceChunker(**params)
    if kind == "heading":
        return HeadingChunker(**params)
    raise ValueError(f"Unknown chunker type: {kind}")
