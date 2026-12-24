from pathlib import Path

import pytest

from ctxlab.corpus import Chunk, Document, load_documents, load_qa

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def docs():
    return load_documents(ROOT / "data" / "docs")


@pytest.fixture(scope="session")
def qa():
    return load_qa(ROOT / "data" / "qa.jsonl")


@pytest.fixture
def toy_chunks():
    return [
        Chunk("a#0", "a", "Late fees are 1.5% of the outstanding amount every 7 days."),
        Chunk("b#0", "b", "Drivers may drive for a maximum of 9 hours in a single day."),
        Chunk("c#0", "c", "Cold rooms are kept between 2 and 8 degrees Celsius."),
        Chunk("d#0", "d", "The fuel surcharge never exceeds 15% of the freight charge."),
    ]


@pytest.fixture
def toy_doc():
    text = """# Policy

Intro sentence one. Intro sentence two.

## Section A

Alpha rule one. Alpha rule two. Alpha rule three.

## Section B

Beta rule one.
"""
    return Document("policy", "Policy", text)
