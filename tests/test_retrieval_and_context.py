from ctxlab.context import build_context, edges_order
from ctxlab.corpus import Chunk
from ctxlab.retrievers import BM25Retriever, HybridRetriever, TfidfRetriever, make_retriever


def test_bm25_ranks_matching_chunk_first(toy_chunks):
    hits = BM25Retriever().index(toy_chunks).search("how many hours can drivers drive", k=2)
    assert hits[0].chunk.chunk_id == "b#0"
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_tfidf_ranks_matching_chunk_first(toy_chunks):
    hits = TfidfRetriever().index(toy_chunks).search("cold room temperature celsius", k=3)
    assert hits[0].chunk.chunk_id == "c#0"


def test_no_match_returns_nothing(toy_chunks):
    assert BM25Retriever().index(toy_chunks).search("zebra giraffe") == []
    assert TfidfRetriever().index(toy_chunks).search("") == []


def test_hybrid_rrf_scores_are_sum_of_reciprocal_ranks(toy_chunks):
    hybrid = HybridRetriever([BM25Retriever(), TfidfRetriever()], rrf_k=60).index(toy_chunks)
    top = hybrid.search("fuel surcharge cap", k=1)[0]
    assert top.chunk.chunk_id == "d#0"
    assert abs(top.score - 2 / 61) < 1e-9  # ranked 1st by both retrievers


def test_make_retriever_names():
    assert make_retriever("bm25").name == "bm25"
    assert make_retriever("hybrid").name == "hybrid-rrf(bm25+tfidf)"


def test_edges_order_puts_best_at_both_ends():
    assert edges_order([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2]
    assert edges_order([]) == []


def test_build_context_labels_sources_in_order(toy_chunks):
    hits = BM25Retriever().index(toy_chunks).search("fee surcharge charge", k=4)
    ctx = build_context(hits)
    assert ctx.text.startswith("[S1] (from ")
    assert len(ctx.sources) == len(hits)


def test_build_context_dedupes_near_copies():
    a = Chunk("x#0", "x", "Late fees are 1.5% every 7 days after the due date.")
    b = Chunk("x#1", "x", "Late fees are 1.5% every 7 days after the due date. Extra.")
    hits = BM25Retriever().index([a, b]).search("late fees due date", k=2)
    assert len(build_context(hits, dedupe_threshold=0.8).sources) == 1
    assert len(build_context(hits, dedupe_threshold=None).sources) == 2


def test_build_context_respects_token_budget(toy_chunks):
    hits = BM25Retriever().index(toy_chunks).search("fee drivers cold surcharge", k=4)
    ctx = build_context(hits, token_budget=20, dedupe_threshold=None)
    assert 1 <= len(ctx.sources) < len(hits)
