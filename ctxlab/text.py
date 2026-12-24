"""Text utilities shared by chunkers, retrievers and metrics.

Kept dependency-free on purpose: the whole retrieval and evaluation core runs on the
Python standard library, so experiments are reproducible offline and in CI.
"""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how
    i if in into is it its may might must no not of on or our shall should so than that the
    their them then there these they this to under up was we were what when where which
    who whom why will with within would you your any all each per""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\-])")


def normalize(text: str) -> str:
    """Lowercase, strip accents and collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text.lower()).strip()


def stem(token: str) -> str:
    """A very small suffix stripper. Enough to match 'fees'/'fee', 'charged'/'charge'."""
    if token.isdigit() or len(token) <= 3:
        return token
    for suffix in ("ations", "ation", "ingly", "ing", "edly", "ed", "ies", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            base = token[: -len(suffix)]
            return base + "y" if suffix == "ies" else base
    return token


def tokenize(text: str, *, remove_stopwords: bool = True, stemming: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize(text))
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stemming:
        tokens = [stem(t) for t in tokens]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences; list items and headings each count as one sentence."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*").strip()
        if not line:
            continue
        sentences.extend(s.strip() for s in _SENTENCE_RE.split(line) if s.strip())
    return sentences


def approx_tokens(text: str) -> int:
    """Rough LLM token estimate (about 0.75 words per token) used for context budgets."""
    return max(1, round(len(text.split()) / 0.75))
