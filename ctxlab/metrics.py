"""Retrieval and answer metrics.

Relevance labels come from the QA set's `evidence` field: a chunk is relevant to a
question when it contains the evidence text (after normalisation). That makes the
labels independent of any chunking strategy, so strategies can be compared fairly.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .corpus import Chunk
from .llm import IDK
from .retrievers import Hit
from .text import normalize, tokenize

_CITE_RE = re.compile(r"\[S(\d+)\]")


def is_relevant(chunk: Chunk, evidence: str | None) -> bool:
    return evidence is not None and normalize(evidence) in normalize(chunk.text)


def recall_at_k(hits: list[Hit], evidence: str) -> float:
    return 1.0 if any(is_relevant(h.chunk, evidence) for h in hits) else 0.0


def reciprocal_rank(hits: list[Hit], evidence: str) -> float:
    for h in hits:
        if is_relevant(h.chunk, evidence):
            return 1.0 / h.rank
    return 0.0


def ndcg_at_k(hits: list[Hit], evidence: str, n_relevant_in_corpus: int) -> float:
    dcg = sum(1.0 / math.log2(h.rank + 1) for h in hits if is_relevant(h.chunk, evidence))
    ideal_n = min(n_relevant_in_corpus, len(hits)) if hits else 0
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


def is_abstention(answer: str) -> bool:
    return normalize(answer).startswith(normalize(IDK).rstrip("."))


def _answer_tokens(text: str) -> list[str]:
    text = _CITE_RE.sub(" ", text)
    return tokenize(text, remove_stopwords=True, stemming=True)


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = _answer_tokens(prediction), _answer_tokens(gold)
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def answer_recall(prediction: str, gold: str) -> float:
    """Share of the gold answer's content words that appear in the prediction.
    More forgiving than F1 for long but correct answers."""
    ref = _answer_tokens(gold)
    if not ref:
        return 0.0
    pred = set(_answer_tokens(prediction))
    return sum(1 for t in ref if t in pred) / len(ref)


def citation_precision(prediction: str, sources: list[Hit], evidence: str) -> float | None:
    """Share of cited [S#] labels that point at a chunk containing the evidence.
    None when the answer cites nothing (reported separately as citation rate)."""
    cited = {int(n) for n in _CITE_RE.findall(prediction)}
    if not cited:
        return None
    good = sum(1 for n in cited if 1 <= n <= len(sources) and is_relevant(sources[n - 1].chunk, evidence))
    return good / len(cited)
