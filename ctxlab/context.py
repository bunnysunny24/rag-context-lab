"""Context engineering: turning retrieved chunks into the text an LLM sees.

Three decisions are exposed and evaluated separately:
1. ordering  - keep retrieval order, or put the strongest chunks at both ends
               ("edges"), since models tend to use the start and end of a long
               context better than the middle;
2. budget    - stop adding chunks once an approximate token budget is reached;
3. dedupe    - drop chunks whose text mostly repeats an earlier chunk (overlapping
               chunkers produce many of these).
"""

from __future__ import annotations

from dataclasses import dataclass

from .retrievers import Hit
from .text import approx_tokens, tokenize


@dataclass(frozen=True)
class BuiltContext:
    text: str
    sources: list[Hit]  # in the order they appear in the context, labelled S1..Sn
    tokens: int


def edges_order(items: list) -> list:
    """Reorder [1,2,3,4,5] -> [1,3,5,4,2]: best items at the start and the end."""
    front, back = [], []
    for i, item in enumerate(items):
        (front if i % 2 == 0 else back).append(item)
    return front + back[::-1]


def _overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def build_context(
    hits: list[Hit],
    *,
    ordering: str = "ranked",
    token_budget: int | None = None,
    dedupe_threshold: float | None = 0.8,
) -> BuiltContext:
    kept: list[Hit] = []
    used = 0
    for hit in hits:
        if dedupe_threshold is not None and any(_overlap(hit.chunk.text, k.chunk.text) >= dedupe_threshold for k in kept):
            continue
        cost = approx_tokens(hit.chunk.text)
        if token_budget is not None and kept and used + cost > token_budget:
            break
        kept.append(hit)
        used += cost

    if ordering == "edges":
        kept = edges_order(kept)
    elif ordering != "ranked":
        raise ValueError(f"Unknown ordering: {ordering}")

    blocks = [f"[S{i}] (from {h.chunk.doc_id}) {h.chunk.text}" for i, h in enumerate(kept, 1)]
    return BuiltContext(text="\n\n".join(blocks), sources=kept, tokens=used)
