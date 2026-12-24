import json

import pytest

from ctxlab.chunking import HeadingChunker
from ctxlab.evaluate import RunConfig, evaluate_config, run_experiments
from ctxlab.llm import ExtractiveLLM, LLM
from ctxlab.metrics import is_relevant
from ctxlab.retrievers import make_retriever
from ctxlab.tools import default_tools, parse_action, run_agent, safe_calculate

from .conftest import ROOT


def test_safe_calculate_arithmetic():
    assert safe_calculate("200 * 100") == 20000
    assert safe_calculate("(100 - 90) // 2") == 5
    assert safe_calculate("1,000 + 1") == 1001


@pytest.mark.parametrize("expr", ["__import__('os')", "a + 1", "2 ** 1000", "open('x')"])
def test_safe_calculate_rejects_anything_else(expr):
    with pytest.raises(Exception):
        safe_calculate(expr)


def test_parse_action():
    assert parse_action('{"tool": "calculator", "args": {"expression": "1+1"}}')["tool"] == "calculator"
    assert parse_action('Sure! {"final": "done"}') == {"final": "done"}
    assert parse_action("plain text") == {"final": "plain text"}


class ScriptedLLM(LLM):
    """Replays fixed replies and records what it was shown."""

    def __init__(self, replies):
        self.replies, self.seen, self.name = list(replies), [], "scripted"

    def chat(self, messages):
        self.seen.append(messages[-1]["content"])
        return self.replies.pop(0)


def test_agent_uses_search_then_calculator(docs):
    retriever = make_retriever("bm25").index(HeadingChunker().chunk_all(docs))
    llm = ScriptedLLM(
        [
            json.dumps({"tool": "search_docs", "args": {"query": "standard liability per kilogram"}}),
            json.dumps({"tool": "calculator", "args": {"expression": "200 * 100"}}),
            json.dumps({"final": "20,000 rupees [S1]"}),
        ]
    )
    result = run_agent(llm, "Max compensation for a lost 200 kg shipment?", default_tools(retriever))
    assert result.answer == "20,000 rupees [S1]"
    assert [s["tool"] for s in result.steps] == ["search_docs", "calculator"]
    assert "100 rupees per kilogram" in result.steps[0]["observation"]
    assert result.steps[1]["observation"] == "20000"


def test_agent_reports_unknown_tools_and_stops(docs):
    retriever = make_retriever("bm25").index(HeadingChunker().chunk_all(docs))
    llm = ScriptedLLM([json.dumps({"tool": "web_search", "args": {}})] * 2)
    result = run_agent(llm, "q", default_tools(retriever), max_steps=2)
    assert result.answer == "I don't know."
    assert "unknown tool" in result.steps[0]["observation"]


def test_every_evidence_quote_exists_in_its_document(docs, qa):
    by_id = {d.doc_id: d for d in docs}
    for item in qa:
        if item.answerable:
            assert item.evidence in by_id[item.doc_id].text, item.qid


def test_heading_chunks_contain_every_evidence_quote(docs, qa):
    chunks = HeadingChunker().chunk_all(docs)
    for item in qa:
        if item.answerable:
            assert any(is_relevant(c, item.evidence) for c in chunks), item.qid


def test_evaluate_config_smoke(docs, qa):
    cfg = RunConfig(chunker={"type": "heading"}, retriever="bm25", k=3)
    summary, rows = evaluate_config(cfg, docs, qa, ExtractiveLLM())
    assert len(rows) == len(qa)
    for key in ("recall@k", "mrr", "ndcg@k", "answer_recall", "correct_abstain_rate"):
        assert 0.0 <= summary[key] <= 1.0
    assert summary["recall@k"] > 0.7  # a regression guard for retrieval quality


def test_run_experiments_writes_reports(tmp_path):
    config = {
        "docs": str(ROOT / "data" / "docs"),
        "qa": str(ROOT / "data" / "qa.jsonl"),
        "chunkers": [{"type": "heading"}],
        "retrievers": ["bm25", "hybrid"],
        "k": [2],
    }
    summaries = run_experiments(config, tmp_path)
    assert len(summaries) == 2
    assert (tmp_path / "summary.md").read_text().count("\n| ") >= 2
    assert json.loads((tmp_path / "summary.json").read_text())[0]["config"]
