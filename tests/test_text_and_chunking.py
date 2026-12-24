import pytest

from ctxlab.chunking import FixedSizeChunker, HeadingChunker, SentenceChunker, make_chunker
from ctxlab.text import split_sentences, stem, tokenize


def test_tokenize_removes_stopwords_and_stems():
    assert tokenize("The fees are charged") == ["fee", "charg"]
    assert "the" not in tokenize("the late fee")
    assert tokenize("1.5% late fee") == ["1.5", "late", "fee"]


def test_stem_keeps_short_words_and_numbers():
    assert stem("bus") == "bus"
    assert stem("2026") == "2026"
    assert stem("deliveries") == "delivery"


def test_split_sentences_handles_lists_and_prose():
    text = "First sentence. Second sentence.\n- A list item\n# Heading"
    assert split_sentences(text) == ["First sentence.", "Second sentence.", "A list item", "# Heading"]


def test_fixed_chunker_overlap_and_coverage(toy_doc):
    chunks = FixedSizeChunker(size=6, overlap=2).chunk(toy_doc)
    words = toy_doc.text.split()
    assert chunks[0].text.split() == words[:6]
    assert chunks[1].text.split()[:2] == words[4:6]  # overlap of 2 words
    covered = set()
    for i, c in enumerate(chunks):
        covered.update(range(i * 4, i * 4 + len(c.text.split())))
    assert covered >= set(range(len(words)))


def test_fixed_chunker_rejects_bad_overlap():
    with pytest.raises(ValueError):
        FixedSizeChunker(size=10, overlap=10)


def test_sentence_chunker_never_splits_a_sentence(toy_doc):
    chunks = SentenceChunker(max_sentences=2, overlap_sentences=0).chunk(toy_doc)
    for sentence in split_sentences(toy_doc.text):
        assert any(sentence in c.text for c in chunks), sentence


def test_heading_chunker_one_chunk_per_section_with_titles(toy_doc):
    chunks = HeadingChunker().chunk(toy_doc)
    assert [c.section for c in chunks] == ["Policy", "Section A", "Section B"]
    assert chunks[1].text.startswith("Policy - Section A: Alpha rule one.")


def test_heading_chunker_splits_long_sections(toy_doc):
    chunks = HeadingChunker(max_words=3).chunk(toy_doc)
    section_a = [c for c in chunks if c.section == "Section A"]
    assert len(section_a) >= 1 and all(c.text.startswith("Policy - Section A:") for c in section_a)


def test_make_chunker_from_spec():
    assert make_chunker({"type": "fixed", "size": 50, "overlap": 5}).name == "fixed-50w-overlap5"
    with pytest.raises(ValueError):
        make_chunker({"type": "nope"})
