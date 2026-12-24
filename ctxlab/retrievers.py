"""Retrievers: BM25, TF-IDF cosine, and hybrid fusion.

All three are implemented from scratch (no search library) so every ranking decision
is visible and testable. An embedding retriever can be added by implementing
`Retriever.search` with any embedding API.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .corpus import Chunk
from .text import tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Retriever:
    name = "base"

    def index(self, chunks: list[Chunk]) -> "Retriever":  # pragma: no cover - interface
        raise NotImplementedError

    def search(self, query: str, k: int = 5) -> list[Hit]:  # pragma: no cover - interface
        raise NotImplementedError


class BM25Retriever(Retriever):
    """Okapi BM25 with the usual k1 and b parameters."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.name = "bm25"

    def index(self, chunks: list[Chunk]) -> "BM25Retriever":
        self.chunks = chunks
        self.tfs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return self

    def _score(self, q_terms: list[str], i: int) -> float:
        tf, dl = self.tfs[i], self.lengths[i]
        score = 0.0
        for t in q_terms:
            f = tf.get(t, 0)
            if f:
                score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return score

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q_terms = tokenize(query)
        scored = [(self._score(q_terms, i), i) for i in range(len(self.chunks))]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [Hit(self.chunks[i], s, r) for r, (s, i) in enumerate(scored[:k], 1)]


class TfidfRetriever(Retriever):
    """Cosine similarity between sublinear TF-IDF vectors."""

    def __init__(self):
        self.name = "tfidf"

    def index(self, chunks: list[Chunk]) -> "TfidfRetriever":
        self.chunks = chunks
        tfs = [Counter(tokenize(c.text)) for c in chunks]
        n = len(chunks)
        df = Counter(term for tf in tfs for term in tf)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}
        self.vectors = [self._vec(tf) for tf in tfs]
        return self

    def _vec(self, tf: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(f)) * self.idf.get(t, 0.0) for t, f in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self._vec(Counter(tokenize(query)))
        scored = []
        for i, vec in enumerate(self.vectors):
            s = sum(w * vec.get(t, 0.0) for t, w in q.items())
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [Hit(self.chunks[i], s, r) for r, (s, i) in enumerate(scored[:k], 1)]


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion (RRF) of several retrievers.

    RRF score = sum over retrievers of 1 / (rrf_k + rank). It needs no score
    normalisation, which is why it is a common way to combine keyword and
    embedding search.
    """

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 20):
        self.retrievers, self.rrf_k, self.depth = retrievers, rrf_k, depth
        self.name = "hybrid-rrf(" + "+".join(r.name for r in retrievers) + ")"

    def index(self, chunks: list[Chunk]) -> "HybridRetriever":
        for r in self.retrievers:
            r.index(chunks)
        return self

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for r in self.retrievers:
            for hit in r.search(query, self.depth):
                fused[hit.chunk.chunk_id] = fused.get(hit.chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + hit.rank)
                by_id[hit.chunk.chunk_id] = hit.chunk
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Hit(by_id[cid], s, r) for r, (cid, s) in enumerate(ranked, 1)]


def make_retriever(name: str) -> Retriever:
    if name == "bm25":
        return BM25Retriever()
    if name == "tfidf":
        return TfidfRetriever()
    if name == "hybrid":
        return HybridRetriever([BM25Retriever(), TfidfRetriever()])
    raise ValueError(f"Unknown retriever: {name}")
